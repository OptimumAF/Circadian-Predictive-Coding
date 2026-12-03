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
        max_forward_calls=2,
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
        scope="workflow32 source then state-only isolated F6; no deployed, final, return or CPC claim",
        train_fit=fit,
    )
    proof = encoded(fit)
    metadata_proof = training_proof = probe_data_proof = None
    probe_child = None

    def guard():
        before_step()
        encoder._check()
        if (
            (training_proof is not None and encoded(report.get("training")) != training_proof)
            or (probe_child is not None and report.get("probe") is not probe_child)
            or (
                probe_data_proof is not None
                and encoded(report.get("probe_data")) != probe_data_proof
            )
            or report.get("train_fit") is not fit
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
        if not report["training"]["complete"] or learner.completed_updates != 32:
            raise ValueError("preceding source TRAIN did not complete")
        training_proof = encoded(report["training"])
        observe("after", batch)
        from scripts.run_clm_ticket_workflow import INSTRUCTIONS
        from src.adapters.clm_checkpoint_probes import run_workflow_reserved_probe
        from src.app.clm_reserved_probe import _require_work
        from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
        from src.core.clm_catalog import CLMCatalogTargets
        from src.core.clm_catalog_probe import FrozenProbeCatalogBatch
        from src.core.clm_probe import FrozenProbeChoiceBatch
        from src.core.experience import ExperiencePermissions
        from src.core.temporal_clm_probe import PROBE_QUERIES, reserved_probe_examples

        source_owner, source_pin, source_work = learner._bundle, learner._capture(), learner.work
        rng_owner, work_owner = learner._rng, learner._work
        examples = reserved_probe_examples("after_return", "probe_train")
        ids = tuple(c.candidate_id for c in examples[0].request.allowed_candidates)
        texts = tuple(query + "\n\n" + INSTRUCTIONS for query in PROBE_QUERIES)
        features = encoder.embed_texts(texts, ("tail",) * 4)
        actions = batch.actions[[batch.candidate_ids.index(c) for c in ids]].clone()
        marker = FrozenProbeCatalogBatch(batch.identity, features[:2].clone(), actions, ids)
        labels = CLMCatalogTargets(ids, tuple(ids.index(e.target_id) for e in examples))
        readouts = dict(
            probe_train=FrozenProbeChoiceBatch(
                batch.identity, marker.states, actions, "probe_train"
            ),
            probe_test=FrozenProbeChoiceBatch(
                batch.identity, features[2:].clone(), actions, "probe_test"
            ),
            old_task=FrozenProbeChoiceBatch(batch.identity, batch.states, batch.actions, "train"),
        )
        report["probe_data"] = dict(
            queries=list(PROBE_QUERIES),
            encoded_sequences=4,
            candidate_ids=list(ids),
            candidate_indices=list(labels.candidate_indices),
            examples={
                role: [asdict(e) for e in reserved_probe_examples("after_return", role)]
                for role in ("probe_train", "probe_test")
            },
        )
        probe_data_proof = encoded(report["probe_data"])
        probe_child = report["probe"] = {}
        persist()
        learner._require_original(source_owner, source_pin)
        _require_work(learner.work, source_work)
        if learner._rng is not rng_owner or learner._work is not work_owner:
            raise ValueError("F encoding changed source native owners")
        run_workflow_reserved_probe(
            learner,
            (marker, labels),
            readouts,
            (batch, targets),
            probe_child,
            permissions=ExperiencePermissions(training=True),
            budget=ToyBudgetSession(ToyExecutionBudget(max_training_updates=6), lambda: 0.0),
            parameter_scope="state_only",
            before_step=guard,
            save=persist,
        )
        # Score cached values only after BOTH original allowances have completed.
        report["probe_scores"] = cached_scores(probe_child, metadata)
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


def cached_scores(child, metadata):
    """Existing metric arithmetic on completed fixed cached rows, never a model."""
    from types import SimpleNamespace
    from src.adapters.clm_checkpoint_probes import _reserved_probe_metrics
    from src.app.clm_reserved_probe import _expected_work, _require_work
    from src.app.clm_workflow_training import summarize_training_fit
    from src.core.temporal_clm_probe import reserved_probe_examples
    from src.core.temporal_decision_sequence import VOCABULARY
    from src.core.typed_decision import DecisionCandidate, DecisionRequest

    if child.get("complete") is not True or child.get("source_update") != 32:
        raise ValueError("finish source and probe before cached scoring")
    scope = child.get("parameter_update_scope", {})
    if scope.get("name") != "state_only" or scope.get("fixed_parameters_unchanged") is not True:
        raise ValueError("completed state-only scope evidence required before cached scoring")
    if child["stream"]["completed_updates"] != 6 or len(child["stream"]["receipts"]) != 6:
        raise ValueError("all six original probe receipts required before scoring")
    _require_work(
        child["probe_work"],
        _expected_work(6, 6, 32, catalog_training=True, readout_candidate_rows=22),
    )
    expected = [
        (p, g) for p in ("before", "after") for g in ("probe_train", "probe_test", "old_task")
    ]
    if [(r["point"], r["group"]) for r in child["readouts"]] != expected:
        raise ValueError("complete original ordered cached readouts required")
    old = []
    for index, row in enumerate(metadata["cases"]):
        request = row["request"]
        old.append(
            SimpleNamespace(
                request=DecisionRequest(
                    request["request_id"],
                    request["query"],
                    tuple(DecisionCandidate(**c) for c in request["allowed_candidates"]),
                ),
                target_id=row["target_id"],
                role=row["role"],
                source_group=row["source_group"],
                phase=("sealed", "ready", "staged")[index % 3],
                concept=VOCABULARY[index // 3],
            )
        )
    result: dict[str, Any] = dict(
        groups={g: {} for g in ("probe_train", "probe_test", "old_task")},
        scope="cached fixed probe endpoints only; no selection or final access",
    )
    for row in child["readouts"]:
        group, point, values = row["group"], row["point"], row["probabilities"]
        examples = old if group == "old_task" else reserved_probe_examples("after_return", group)
        scored = _reserved_probe_metrics(values, examples)
        if group == "old_task":
            scored["training_fit"] = summarize_training_fit(values)
        result["groups"][group][point] = scored
    return result
