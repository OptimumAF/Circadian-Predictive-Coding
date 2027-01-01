"""Check one installed recorded-action comparison and the default study description.

Inputs are the active isolated base wheel and its packaged projection. Emit a
small JSON receipt on success. Never choose a training path or accept its flags.
"""

from collections.abc import Callable
from contextlib import redirect_stdout
from hashlib import sha256
from importlib import import_module, metadata, resources
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
import sys
from typing import Any

Row = dict[str, Any]
PROJECT = "circadian-predictive-coding"
COMMAND = "circadian-reward-replay"
REPLAY = "scripts.replay_minigrid_on_policy"
STUDY = "scripts.run_minigrid_on_policy"
DATA = "src.infra.minigrid_reward_data"
RECORD = "4f4e23b23c6839a6487c0e3e52b335a4e16ce60d677726d922cece92b76aca91"
SOURCE = "7539f23fa0f778e5ba9096ff49ee83acaef917072457a154b485396244fb95a4"

# Keep this candidate expectation independent of the installed implementation.
PLAN: Row = dict(
    study="R4.2-705",
    warm="A only, blue then red each true and flipped teacher, #605 96 Adam updates",
    models=[76, 77, 78, 79],
    arms=["frozen", "reinforce"],
    parameters=4647,
    stages=["A", "B", "C_train", "A"],
    train="16 episodes per stage, alternate blue/red, seed 17, full softmax",
    draws="PCG64([705, model seed, stage 1..4, episode 0..15]), paired across arms",
    update="one SGD step per episode, gamma^t G_t, gamma .95, lr 0 vs .05, no baseline",
    probe_test="greedy seed 23, A/B/C_train before and after stages, final E/F only",
    limits=dict(
        resets=788,
        steps=12608,
        steps_per_episode=16,
        warm_updates=384,
        reward_steps=512,
        seconds=600,
        rss_bytes=1024**3,
        report_bytes=8 * 1024**2,
    ),
)
GROUPS = {"initial": 24, "current": 32, "old": 40, "unseen": 24, "E": 8, "F": 8}


def _require(ok: bool, detail: str) -> None:
    if not ok:
        raise ValueError(detail)


def _matches(value: Any, expected: Row, name: str, *, exact: bool = False) -> None:
    _require(type(value) is dict, f"expected object at {name}")
    if exact:
        _require(value.keys() == expected.keys(), f"unexpected keys at {name}")
    for key, target in expected.items():
        item = value.get(key)
        if isinstance(target, dict):
            _matches(item, target, f"{name}.{key}", exact=True)
        elif isinstance(target, list):
            _require(
                type(item) is list
                and len(item) == len(target)
                and all(type(v) is type(t) and v == t for v, t in zip(item, target, strict=True)),
                f"different sequence at {name}.{key}",
            )
        else:
            _require(type(item) is type(target) and item == target, f"different {name}.{key}")


def _scores(table: Any, groups: dict[str, int], expected: int, name: str) -> None:
    _require(type(table) is dict and table.keys() == groups.keys(), f"unexpected {name} groups")
    total = 0
    for key, count in groups.items():
        score = table[key]
        _matches(score, {"episodes": count}, f"{name}.{key}")
        hits = score.get("successes")
        _require(type(hits) is int and 0 <= hits <= count, f"invalid {name}.{key} successes")
        total += hits
    _require(total == expected, f"wrong {name} successes")


def verify(replay: Row, plan: Row) -> Row:
    """Compare decoded CLI output to the pinned study design and selected score cells."""
    _matches(plan, PLAN, "default study", exact=True)
    _matches(
        replay,
        dict(
            mode="recorded_actions",
            study=PLAN["study"],
            source_sha256=SOURCE,
            episodes=788,
            actions=10100,
        ),
        "record",
    )
    _matches(
        replay.get("trace"),
        dict(
            number=788,
            seed=79,
            arm="reinforce",
            role="probe_test",
            stage=4,
            context="F-red",
            cue="red",
        ),
        "last trace",
    )
    arms = replay.get("arms")
    if type(arms) is not dict or set(arms) != set(PLAN["arms"]):
        raise ValueError("wrong comparison arms")
    sampled = {f"{i} {room}": 64 for i, room in enumerate(PLAN["stages"], 1)}
    for name, wins, penalties, score in (("frozen", 121, 0, 0.875), ("reinforce", 117, 1, -0.125)):
        arm = arms[name]
        _require(type(arm) is dict, f"missing {name} scores")
        _scores(arm.get("sampled"), sampled, wins, f"{name}.sampled")
        _scores(arm.get("greedy"), GROUPS, 50, f"{name}.greedy")
        _matches(
            arm["greedy"]["F"],
            dict(successes=2, penalties=penalties, total_return=score),
            f"{name}.F",
        )
    _matches(arms["frozen"]["sampled"]["1 A"], {"successes": 61}, "frozen first A")
    return dict(study=PLAN["study"], episodes=788, actions=10100, plan_only=True)


def _capture(command: Callable[[list[str]], int], args: list[str]) -> Row:
    output = StringIO()
    with redirect_stdout(output):
        status = command(args)
    _require(type(status) is int and status == 0, f"command failed for {args}")
    return json.loads(output.getvalue())


def _installed() -> Row:
    prefix = Path(sys.prefix).resolve()
    _require(sys.flags.isolated == 1 and sys.prefix != sys.base_prefix, "use -I in a fresh venv")
    _require(
        not Path.cwd().resolve().is_relative_to(Path(__file__).resolve().parents[1]),
        "run outside the checkout",
    )
    for backend in ("torch", "torchvision", "minigrid", "gymnasium", "pygame", "mani_skill"):
        _require(find_spec(backend) is None, f"unexpected optional runtime: {backend}")
    numpy = find_spec("numpy")
    _require(
        numpy is not None
        and numpy.origin is not None
        and Path(numpy.origin).resolve().is_relative_to(prefix),
        "require local NumPy",
    )

    (dist,) = metadata.distributions(name=PROJECT)
    records = {str(p): p for p in dist.files or ()}

    def owned(relative: str) -> Path:
        item = records.get(relative)
        if item is None:
            raise ValueError(f"missing wheel member {relative}")
        path = Path(str(dist.locate_file(item))).resolve(strict=True)
        _require(path.is_relative_to(prefix) and path.is_file(), f"foreign file {relative}")
        return path

    (entry,) = dist.entry_points.select(group="console_scripts", name=COMMAND)
    _require(entry.value == f"{REPLAY}:main", "wrong console target")
    origins = {}
    for name in ("scripts", "src", "src.infra", DATA, REPLAY, STUDY):
        spec = find_spec(name)
        if spec is None or spec.origin is None:
            raise ValueError(f"missing module {name}")
        suffix = "/__init__.py" if spec.submodule_search_locations is not None else ".py"
        path = owned(name.replace(".", "/") + suffix)
        _require(Path(spec.origin).resolve() == path, f"unexpected module origin for {name}")
        origins[name] = str(path)

    # The replay prefers a checkout-relative file when it exists.
    checkout = Path(origins[REPLAY]).parents[1] / "examples/minigrid_reward_replay/episodes.json"
    _require(not checkout.is_file(), "checkout replay would shadow installed data")
    bundle = owned(DATA.replace(".", "/") + "/episodes.json")
    resource = resources.files(DATA).joinpath("episodes.json")
    _require(
        isinstance(resource, Path) and resource.resolve() == bundle, "unexpected wheel resource"
    )
    _require(
        bundle.stat().st_size == 211807 and sha256(bundle.read_bytes()).hexdigest() == RECORD,
        "installed trajectory projection differs",
    )

    replay = _capture(entry.load(), ["--episode", "788", "--json"])
    plan = _capture(import_module(STUDY).main, ["--describe"])
    result = verify(replay, plan)
    return dict(
        **result,
        package=PROJECT,
        version=dist.version,
        command=COMMAND,
        modules=origins,
        record=str(bundle),
        record_sha256=RECORD,
        source_sha256=SOURCE,
    )


def main() -> None:
    if len(sys.argv) != 1:
        raise SystemExit("this installed check accepts no arguments")
    print(json.dumps(_installed(), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
