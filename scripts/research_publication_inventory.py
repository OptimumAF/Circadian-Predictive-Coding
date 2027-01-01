"""Build an offline crosswalk from one Git snapshot, never from study files."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import posixpath
import re
import subprocess
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
REGISTER = "constraints/published-run-environments-2026-10-06.publications.json"
REGISTER_BLOB = "5e60a55791f8ad21e1687b1468428e2687cb29c2"
ROUTES = "docs/presentation-evidence-routes.md"
README = "README.md"
Row = dict[str, Any]
LINK = re.compile(r"\[([^]]+)\]\(([^)]+)\)")
DIGEST = re.compile(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])", re.I)
ASSET = re.compile(r"\]\(([^\s)]+\.(?:gif|png|jpe?g|webp|svg|html|pdf|mp4))(?:#[^)]*)?\)", re.I)


def _git(*args: str, data: bytes | None = None) -> bytes:
    return subprocess.check_output(
        ["git", "--no-optional-locks", *args],
        cwd=ROOT,
        input=data,
        timeout=30,
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_NO_REPLACE_OBJECTS": "1"},
    )


def _pages(commit: str, names: list[str]) -> dict[str, str]:
    """Fetch only exact named tracked documentation blobs, without running filters."""
    for name in names:
        if name != README and not re.fullmatch(r"docs/[a-zA-Z0-9_-]+\.md", name):
            raise ValueError(f"outside documentation scope: {name}")
    request = "".join(f"{commit}:{name}\n" for name in names)
    output = _git("cat-file", "--batch", data=request.encode())
    pages = {}
    offset = 0
    for name in names:
        end = output.index(b"\n", offset)
        header = output[offset:end].split()
        if len(header) != 3 or header[1] != b"blob":
            raise ValueError(f"missing guide: {name}")
        start = end + 1
        offset = start + int(header[2]) + 1
        pages[name] = output[start : offset - 1].decode("utf-8")
    return pages


def _guide_path(link: str) -> str:
    return posixpath.normpath("docs/" + link.split("#", 1)[0])


def _routes(text: str) -> tuple[dict[str, Row], dict[str, Row]]:
    routes: dict[str, Row] = {}
    assets: dict[str, Row] = {}
    for line in text.splitlines():
        if not line.startswith("| ["):
            continue
        claim, count, scope, action = (field.strip() for field in line[1:-1].split("|"))
        family, target = LINK.findall(claim)[0]
        if family in routes:
            raise ValueError(f"duplicate family: {family}")
        # Guides in either column can point to different sections of the same file.
        guide_links = LINK.findall(scope) + LINK.findall(action)
        routes[family] = {
            "claim": _guide_path(target),
            "paths": int(count),
            "stage": scope.split()[0],
            "guides": list(dict.fromkeys(_guide_path(link) for _, link in guide_links)),
            "limit": action,
        }
    header = "| Family | Role | Asset paths relative to this guide |"
    if text.count(header) != 1:
        raise ValueError("missing or duplicated legacy asset table")
    table = text.split(header)[1].split("\n\n", 1)[0]
    for line in table.splitlines()[2:]:
        group, role, names = (field.strip() for field in line[1:-1].split("|"))
        for target in re.findall(r"`([^`]+)`", names):
            path = _guide_path(target)
            if path in assets:
                raise ValueError(f"duplicate asset: {path}")
            assets[path] = {"family": group, "role": role}
    return routes, assets


def _by_key(rows: list[Row], key: str) -> dict[str, Row]:
    indexed = {row[key]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"duplicate register {key}")
    return indexed


def _memberships(register: Row, routes: dict[str, Row]) -> dict[str, Row]:
    """Use explicit membership in both directions. Overlapping prefixes are hints."""
    families = _by_key(register["publications"], "id")
    records = _by_key(register["records"], "path")
    if (
        len(records) != register["summary"]["all_record_rows"]
        or len(families) != register["summary"]["registered_families"]
    ):
        raise ValueError("register header counts differ")
    if routes.keys() != families.keys():
        raise ValueError("route and register families differ")
    owners: dict[str, list[str]] = defaultdict(list)
    for name, family in families.items():
        role = routes[name]
        paths = family["original_paths"]
        if (
            role["stage"] not in {"Indexed", "Later", "Review", "Gap", "Partial"}
            or not role["limit"]
        ):
            raise ValueError(f"invalid current scope: {name}")
        if role["claim"] != family["document"] or role["paths"] != len(paths):
            raise ValueError(f"claim or path count differs: {name}")
        for path in paths:
            if path not in records or path in owners:
                raise ValueError(f"missing or repeated registered path: {path}")
            owners[path].append(name)
    for path, record in records.items():
        if record["publication_ids"] != owners.get(path, []):
            raise ValueError(f"reverse membership differs: {path}")
        identity = record["identity"]
        if (
            not DIGEST.fullmatch(identity["sha256"])
            or type(identity["byte_count"]) is not int
            or identity["byte_count"] < 0
        ):
            raise ValueError(f"invalid registered identity: {path}")
        saved = record["original_saved_metadata"]
        if saved is not None and (saved["identity"] != record["identity"] or saved["path"] != path):
            raise ValueError(f"nested file metadata differs: {path}")
    return records


def _readme_links(readme: str, tracked: set[str], assets: dict[str, Row]) -> list[Row]:
    links = []
    for target in ASSET.findall(readme):
        url = urlsplit(target)
        if url.netloc == "optimumaf.github.io" and url.path.startswith(
            "/Circadian-Predictive-Coding/"
        ):
            key = "docs/" + url.path.removeprefix("/Circadian-Predictive-Coding/")
            delivery = "pages"
        elif url.scheme or url.netloc:
            links.append({"link": target, "delivery": "external"})
            continue
        else:
            key = posixpath.normpath(url.path)
            delivery = "relative"
        links.append(
            {
                "link": target,
                "delivery": delivery,
                "target": key,
                "tracked": key in tracked,
                "legacy": key in assets,
            }
        )
    return links


def _mentions(text: str, paths: dict[str, Row]) -> dict[str, bool]:
    """Report text matches only. The stronger category requires one literal line."""
    by_digest: dict[str, list[str]] = defaultdict(list)
    for path, row in paths.items():
        by_digest[row["identity"]["sha256"]].append(path)
    hits: dict[str, bool] = {}
    for line in text.splitlines():
        for digest in set(DIGEST.findall(line.lower())):
            for path in by_digest.get(digest, []):
                size = paths[path]["identity"]["byte_count"]
                hits.setdefault(path, False)
                # Match a complete token, not a basename, suffix or similar directory.
                if (
                    path in line
                    and re.search(r"(?<![\w./-])" + re.escape(path) + r"(?![\w./-])", line)
                    and re.search(rf"(?<![\w,])(?:{size}|{size:,})(?![\w,])", line)
                ):
                    hits[path] = True
    return hits


def inventory(
    register: Row,
    routes: dict[str, Row],
    assets: dict[str, Row],
    docs: dict[str, str],
    tracked: set[str],
) -> Row:
    """Join by original file path. Do not combine different roles with equal hashes."""
    records = _memberships(register, routes)
    registered_assets = {
        path
        for path in records
        if path.startswith("docs/") and Path(path).suffix in {".gif", ".html", ".png"}
    }
    if registered_assets != assets.keys():
        raise ValueError("publication register and legacy asset table differ")
    links = _readme_links(docs[README], tracked, assets)
    linked = {link["target"] for link in links if link.get("legacy")}
    for path, asset in assets.items():
        if path not in records or records[path]["publication_ids"] != [asset["family"]]:
            raise ValueError(f"asset ownership differs: {path}")
    families = []
    rows = []
    counts = Counter[str]()
    stages = Counter[str]()
    stage_paths = Counter[str]()
    identity_counts = Counter(
        (r["identity"]["byte_count"], r["identity"]["sha256"])
        for r in records.values()
        if r["publication_ids"]
    )
    for pub in register["publications"]:
        family = pub["id"]
        route = routes[family]
        stages[route["stage"]] += 1
        claim = pub["document"]
        names = list(dict.fromkeys([claim, *route["guides"]]))
        roles = {path: records[path] for path in pub["original_paths"]}
        hits = {name: _mentions(docs[name], roles) for name in names}
        stage_paths[route["stage"]] += len(roles)
        families.append(
            {
                "id": family,
                "title": pub["title"],
                "kind": pub["kind"],
                **route,
                "historical_environment_complete": pub["complete_original_execution_environment"],
                "original_line": pub["source_binding"]["line"],
                "original_heading": pub["source_binding"]["section"]["heading"],
                "original_paragraph": pub["source_binding"]["paragraph_identity"],
                "original_document": pub["document_identity"],
                "same_document": _same_identity(docs[claim], pub["document_identity"]),
                "registered_limits": pub["limits"],
                "files_with_assertions": sum(
                    bool(
                        (r["original_saved_metadata"] or {}).get(
                            "original_dependency_assertions_present"
                        )
                    )
                    for r in roles.values()
                ),
                "named_missing": pub["explicit_absent_original_paths"],
                "unresolved": pub["missing_originals_without_known_filenames"],
            }
        )
        for path, record in roles.items():
            cited = [name for name in names if path in hits[name]]
            located = [name for name in cited if hits[name][path]]
            label = "same_line" if located else "digest_only" if cited else "unseen"
            counts[label] += 1
            row = _role(record)
            row["paths_with_identity"] = identity_counts[row["byte_count"], row["sha256"]]
            row.update(
                family=family, mention=label, digest_documents=cited, same_line_documents=located
            )
            if path in assets:
                row["legacy_asset"] = {
                    "role": assets[path]["role"],
                    "tracked": path in tracked,
                    "readme_target": path in linked,
                }
            rows.append(row)

    others = [_role(row) for row in records.values() if not row["publication_ids"]]
    return {
        "scope": "Stored publication metadata and documented limits only. Original contents, independence, physical measures and figure availability require separate review.",
        "summary": {
            "families": len(families),
            "stages": dict(stages),
            "paths_by_stage": dict(stage_paths),
            "members": len(rows),
            "distinct_member_identities": len(identity_counts),
            "claim_documents": len({row["claim"] for row in families}),
            "members_with_saved_assertions": sum(r["saved_assertions"] is True for r in rows),
            "mentions": dict(counts),
            "unassigned": len(others),
            "legacy_assets": len(assets),
            "readme_legacy": len(linked),
            "outside_legacy": [link["target"] for link in links if link.get("legacy") is False],
            "readme_claim_families": sum(row["claim"] == README for row in families),
            "readme_member_paths": sum(row["paths"] for row in families if row["claim"] == README),
            "untracked_local_links": [
                link["target"] for link in links if link.get("tracked") is False
            ],
            "untracked_legacy_assets": sorted(assets.keys() - tracked),
            "changed_claim_documents": sorted(
                {item["claim"] for item in families if not item["same_document"]}
            ),
            "named_gaps": sum(len(item["named_missing"]) for item in families),
            "unresolved_descriptions": sum(len(item["unresolved"]) for item in families),
        },
        "families": families,
        "members": rows,
        "unassigned": others,
        "readme_links": links,
    }


def _same_identity(text: str, identity: Row) -> bool:
    body = text.encode("utf-8")
    return identity == {"byte_count": len(body), "sha256": sha256(body).hexdigest()}


def _role(record: Row) -> Row:
    saved = record["original_saved_metadata"]
    return {
        "path": record["path"],
        **record["identity"],
        "role": record["reviewed_role"],
        "saved_assertions": None
        if saved is None
        else saved["original_dependency_assertions_present"],
    }


def current() -> Row:
    """Resolve HEAD once so a concurrent update cannot mix tracked revisions."""
    commit = _git("rev-parse", "HEAD").decode().strip()
    if _git("rev-parse", f"{commit}:{REGISTER}").decode().strip() != REGISTER_BLOB:
        raise ValueError("unexpected dated register identity")
    register = json.loads(_git("cat-file", "blob", REGISTER_BLOB))
    routes, assets = _routes(_pages(commit, [ROUTES])[ROUTES])
    names = {README}
    for role in routes.values():
        names.update([role["claim"], *role["guides"]])
    # A cited run path never becomes a documentation input.
    if names.intersection(record["path"] for record in register["records"]):
        raise ValueError("guide overlaps registered study record")
    pages = _pages(commit, sorted(names))
    # Only the README link names and legacy assets need tree-presence information.
    tree = {
        name.decode() for name in _git("ls-tree", "-rz", "--name-only", commit).split(b"\0") if name
    }
    return {
        "revision": commit,
        "register": REGISTER,
        "register_blob": REGISTER_BLOB,
        "original_revision": register["source_head"],
        **inventory(register, routes, assets, pages, tree),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--all", action="store_true", help="show the full path and document inventory"
    )
    group.add_argument("--family", help="show one registered family and its members")
    args = parser.parse_args()
    report = current()
    if args.family is not None:
        if args.family not in {family["id"] for family in report["families"]}:
            parser.error("unknown registered family")
        report["family_filter"] = args.family
        for section, key in (("families", "id"), ("members", "family")):
            report[section] = [row for row in report[section] if row[key] == args.family]
        del report["unassigned"]
        del report["readme_links"]
    elif not args.all:
        for section in ("members", "unassigned", "readme_links"):
            del report[section]
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
