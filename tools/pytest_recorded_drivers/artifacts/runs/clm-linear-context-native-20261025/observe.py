"""Finite #167 operation/serialization observation; no learner or model export."""

from contextlib import contextmanager
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

import scripts.clm_linear_context_workflow as composition
import scripts.run_ticket_workflow as teacher
import src.app.ticket_workflow as workflow
import src.adapters.clm_linear_fit_control as control
import src.core.wide_categorical_linear_fit as wide
from src.adapters.clm_frozen_encoder import FrozenCLMEncoder

_DUMPS = json.dumps
CAPS = dict(
    loads=1,
    load_returns=1,
    encoder_calls=86,
    encoder_returns=86,
    encoder_forwards=86,
    forward_returns=86,
    sequences=102,
    padded_slots=8192,
    token_ids=8192,
    fits=3,
    fit_returns=3,
    fit_rows=36,
    readouts=84,
    readout_returns=84,
    readout_rows=84,
    episodes=14,
    episode_returns=14,
    dispatches=108,
    dispatch_returns=108,
    modules=2500,
    head_forwards=0,
    backwards=0,
    random_physical_elements=16_000_000_000,
    random_meta_elements=16_000_000_000,
    rng_elements=16_000_000,
    json_serialized_bytes=256 * 1024**2,
    json_utf8_copy_bytes=256 * 1024**2,
)


def write_observation(stage, ledger):
    """Terminal observer receipt has its own128KiB storage reservation."""
    text = _DUMPS(ledger, indent=2, allow_nan=False) + "\n"
    if len(text.encode("utf8")) > 128 * 1024:
        raise ValueError("167 observer receipt storage exhausted")
    (Path(stage) / "case-work.json").write_text(text, encoding="utf8")


@contextmanager
def observe(study, ledger, *, persist=lambda: None, caps=None):
    limits = dict(CAPS if caps is None else caps)
    if limits.keys() != CAPS.keys():
        raise ValueError("167 observation requires every declared quota")
    counts = ledger["counts"] = dict.fromkeys(limits, 0)
    ledger.update(
        complete=False,
        counter_scope="wrapped port attempts/returns and logical serialized bytes; not total allocation/FLOPs",
    )
    patches: list[Any] = []
    hooks: list[Any] = []
    stopped = False
    encoder_owner = None

    def check():
        nonlocal stopped
        if stopped:
            raise ValueError("167 observer stopped; no further work")
        for key, value in counts.items():
            if type(value) is not int or value < 0 or value > limits[key]:
                stopped = True
                raise ValueError(f"167 quota exceeded: {key}={value}>{limits[key]}")

    def charge(**values):
        check()
        for key, value in values.items():
            counts[key] += value
        check()

    def patch(owner, name, value):
        original = getattr(owner, name)
        patches.append((owner, name, original))
        setattr(owner, name, value)
        return original

    def dumps(*args, **kwargs):
        check()
        text = original_dumps(*args, **kwargs)
        size = len(text.encode("utf8"))
        charge(json_serialized_bytes=size, json_utf8_copy_bytes=size)
        return text

    def module(self, *args, **kwargs):
        charge(modules=1)
        return original_module(self, *args, **kwargs)

    def copied_module(self, *args, **kwargs):
        charge(modules=1)
        return original_copy(self, *args, **kwargs)

    def forward(module, args, inputs):
        ids = inputs["input_ids"]
        if ids.ndim != 2 or ids.shape[1] > 64:
            raise ValueError("167 original sequence exceeds64 tokens")
        charge(encoder_forwards=1, sequences=len(ids), padded_slots=ids.numel())
        persist()

    def returned_forward(module, args, result):
        charge(forward_returns=1)

    def head(module, args):
        charge(head_forwards=1)

    def load(*args, **kwargs):
        charge(loads=1)
        persist()
        value = original_load(*args, **kwargs)
        charge(load_returns=1)
        hooks.append(value.model.register_forward_pre_hook(forward, with_kwargs=True))
        hooks.append(value.model.register_forward_hook(returned_forward))
        for item in (value.state_head, value.action_head):
            hooks.append(item.register_forward_pre_hook(head))
        ledger["source_loading_info"] = value.loading_info if hasattr(value, "loading_info") else {}
        persist()
        return value

    def ids(self, text):
        result = original_ids(self, text)
        charge(token_ids=len(result))
        return result

    def embed(self, texts, keeps):
        nonlocal encoder_owner
        if encoder_owner is not None and encoder_owner is not self:
            raise ValueError("167 permits only one frozen encoder owner")
        encoder_owner = self
        charge(encoder_calls=1)
        try:
            value = original_embed(self, texts, keeps)
            charge(encoder_returns=1)
            return value
        finally:
            ledger["encoder_work"] = self.work
            persist()

    def solve(a, b, *args, **kwargs):
        if a.shape[1] > 4097 or b.shape[1] > 6:
            raise ValueError("167 original solve geometry differs")
        charge(fits=1, fit_rows=len(a))
        persist()
        result = original_solve(a, b, *args, **kwargs)
        charge(fit_returns=1)
        persist()
        return result

    def read(model, features, columns=None):
        charge(readouts=1, readout_rows=len(features))
        result = (
            original_full(model, features)
            if columns is None
            else original_active(model, features, columns)
        )
        charge(readout_returns=1)
        return result

    def episode(*args, **kwargs):
        charge(episodes=1)
        persist()
        result = original_episode(*args, **kwargs)
        charge(episode_returns=1)
        persist()
        return result

    def dispatch(*args, **kwargs):
        charge(dispatches=1)
        result = original_dispatch(*args, **kwargs)
        charge(dispatch_returns=1)
        return result

    def rng():
        value = original_rng()
        charge(rng_elements=value.numel())
        return value

    def backward(*args, **kwargs):
        charge(backwards=1)
        raise ValueError("167 backward is forbidden")

    def random(original):
        def wrapped(tensor, *args, **kwargs):
            key = (
                "random_meta_elements"
                if tensor.device.type == "meta"
                else "random_physical_elements"
            )
            charge(**{key: tensor.numel()})
            return original(tensor, *args, **kwargs)

        return wrapped

    original_dumps = patch(json, "dumps", dumps)
    original_module = patch(torch.nn.Module, "__init__", module)
    original_copy = patch(torch.nn.Module, "__setstate__", copied_module)
    original_load = patch(study, "load_local_clm", load)
    original_ids = patch(FrozenCLMEncoder, "_ids", ids)
    original_embed = patch(FrozenCLMEncoder, "embed_texts", embed)
    original_solve = patch(np.linalg, "lstsq", solve)
    original_full = patch(wide, "predict_wide_categorical_linear", read)
    original_active = patch(wide, "predict_wide_categorical_active", read)
    patch(control, "predict_wide_categorical_linear", read)
    patch(control, "predict_wide_categorical_active", read)
    original_episode = patch(workflow, "run_workflow_episode", episode)
    patch(composition, "run_workflow_episode", episode)
    original_dispatch = patch(workflow, "dispatch_workflow", dispatch)
    patch(teacher, "dispatch_workflow", dispatch)
    original_rng = patch(torch, "get_rng_state", rng)
    patch(torch.random, "get_rng_state", rng)
    patch(torch.Tensor, "backward", backward)
    for name in ("normal_", "uniform_", "random_"):
        original = getattr(torch.Tensor, name)
        patch(torch.Tensor, name, random(original))
    try:
        yield check
        check()
    finally:
        for hook in hooks:
            hook.remove()
        for owner, name, original in reversed(patches):
            setattr(owner, name, original)
        ledger.update(
            wrappers_restored=True,
            quota_stopped=stopped,
            unreturned_work_unknown=any(
                counts[a] > counts[b]
                for a, b in (
                    ("loads", "load_returns"),
                    ("fits", "fit_returns"),
                    ("encoder_calls", "encoder_returns"),
                    ("encoder_forwards", "forward_returns"),
                    ("readouts", "readout_returns"),
                    ("episodes", "episode_returns"),
                    ("dispatches", "dispatch_returns"),
                )
            ),
        )
