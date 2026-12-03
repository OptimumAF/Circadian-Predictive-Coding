"""One fixed TRAIN qualification through existing ports; no serving or selection."""

from copy import deepcopy
from dataclasses import asdict
import json
from typing import Any

import torch

from scripts.run_clm_ticket_workflow import training_inputs, _training_fit_readout
from src.adapters.clm_catalog_learner import CLMCatalogLearner
from src.adapters.clm_decision import _geometry
from src.adapters.clm_frozen_encoder import FrozenCLMEncoder
from src.adapters.clm_head_learner import _equal
from src.app.clm_workflow_training import fit_catalog_workflow
from src.core.clm_catalog import CATALOG_OBJECTIVE
from src.core.clm_head import CLMHeadPolicy


def encoded(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def run_loaded(loaded, report, *, before_step=lambda: None, save=lambda: None):
    """Fresh32 policy, two guarded TRAIN reads, original delayed fitter, no tasks."""
    if type(report) is not dict or any(k in report for k in ("training", "train_fit", "identity")):
        raise ValueError("TRAIN-only case requires unused source/report keys")
    rng = torch.get_rng_state().clone()
    owners = loaded.state_head, loaded.action_head, loaded.logit_scale
    original = tuple(deepcopy(h.state_dict()) for h in owners[:2]) + (owners[2].detach().clone(),)
    modes = tuple(tuple(m.training for m in h.modules()) for h in owners[:2])
    parameters = tuple(p for h in owners[:2] for p in h.parameters())
    traits = tuple(
        (p.requires_grad, p.grad, p._version, p.untyped_storage().data_ptr()) for p in parameters
    )
    projection = _geometry(loaded.state_head, loaded.identity.embedding_dim)
    if _geometry(loaded.action_head, loaded.identity.embedding_dim) != projection:
        raise ValueError("TRAIN-only heads require matching native geometry")
    encoder = FrozenCLMEncoder(
        loaded.model,
        loaded.tokenizer,
        identity=loaded.identity,
        max_sequences=11,
        max_forward_calls=1,
    )
    state, action = deepcopy(loaded.state_head), deepcopy(loaded.action_head)
    state.requires_grad_(True)
    action.requires_grad_(True)
    learner = CLMCatalogLearner(
        state,
        action,
        loaded.logit_scale.detach().clone(),
        identity=loaded.identity,
        policy=CLMHeadPolicy(
            projection_dim=projection, max_updates=32, max_rows=12, max_restores=0
        ),
    )
    del state, action
    fit: dict[str, Any] = dict(
        role="train", definition="workflow_train_probability_margin_v1", readouts=[]
    )
    report.update(
        complete=False,
        identity=asdict(loaded.identity),
        objective=CATALOG_OBJECTIVE,
        scope="fixed known TRAIN only; no task, final, probe or CPC claim",
        train_fit=fit,
    )
    proof = encoded(fit)
    metadata_proof = None

    def guard():
        before_step()
        encoder._check()
        if (
            report.get("train_fit") is not fit
            or encoded(fit) != proof
            or (
                metadata_proof is not None
                and encoded(report.get("training_data")) != metadata_proof
            )
        ):
            raise ValueError("original TRAIN preparation or preceding readout changed")
        current = loaded.state_head, loaded.action_head, loaded.logit_scale
        if (
            any(a is not b for a, b in zip(current, owners, strict=True))
            or not _equal(tuple(h.state_dict() for h in current[:2]), original[:2])
            or not torch.equal(current[2], original[2])
            or tuple(tuple(m.training for m in h.modules()) for h in current[:2]) != modes
            or any(
                (p.requires_grad, p._version, p.untyped_storage().data_ptr()) != (t[0], t[2], t[3])
                or p.grad is not t[1]
                for p, t in zip(parameters, traits, strict=True)
            )
            or not torch.equal(torch.get_rng_state(), rng)
        ):
            raise ValueError(
                "original loaded head owner, values, gradients, modes or caller RNG changed"
            )

    def persist():
        report.update(source_work=learner.work, encoder_work=encoder.work)
        guard()
        save()
        guard()

    def observe(point, batch):
        nonlocal proof
        guard()
        row = dict(point=point, completed_updates=learner.completed_updates, complete=False)
        fit["readouts"].append(row)
        proof = encoded(fit)
        persist()
        outcome: dict[str, Any] = {}
        try:
            _training_fit_readout(learner, batch, outcome)
            guard()
        finally:
            preserved = json.loads(proof)
            preserved["readouts"][-1].update(outcome)
            report["preserved_train_fit"] = preserved
        row.update(outcome, complete=True)
        proof = encoded(fit)
        report.pop("preserved_train_fit", None)
        persist()

    try:
        guard()
        batch, targets, metadata = training_inputs(encoder, public_observation_train=True)
        report["training_data"] = metadata
        metadata_proof = encoded(metadata)
        observe("before", batch)
        fit_catalog_workflow(
            learner, batch, targets, report, passes=32, before_step=guard, save=persist
        )
        observe("after", batch)
        report["complete"] = True
        persist()
    except Exception as error:
        report.update(complete=False, error=f"{type(error).__name__}: {error}"[:512])
        raise
    finally:
        report.update(source_work=learner.work, encoder_work=encoder.work)
        try:
            guard()
            report["loaded_heads_and_caller_rng_preserved"] = True
        except Exception as error:
            report["loaded_heads_and_caller_rng_preserved"] = False
            report["preservation_error"] = f"{type(error).__name__}: {error}"[:512]
            report["complete"] = False
            raise
        finally:
            save()
    return report
