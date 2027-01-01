"""Invented one-byte CLM layout controls. No released payload or numerical runtime."""

from hashlib import sha1, sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src.infra import clm_local_loader as loader


class TestLocalClmInputs(TestCase):
    def setUp(self):
        work = TemporaryDirectory(prefix="clm-layout-")
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.model = self.root / "encoder"
        self.model.mkdir()
        self.asset = self.model / "config.json"
        self.asset.write_bytes(b"a")
        self.head = self.root / "head.pt"
        self.head.write_bytes(b"h")

        self.enterContext(
            patch.object(
                loader,
                "ENCODER_FILES",
                {
                    "config.json": dict(
                        bytes=1, kind="git_blob_sha1", digest=sha1(b"blob 1\0a").hexdigest()
                    )
                },
            )
        )
        self.enterContext(patch.object(loader, "HEAD_BYTES", 1))
        self.enterContext(patch.object(loader, "HEAD_SHA256", sha256(b"h").hexdigest()))
        self.enterContext(patch.dict(sys.modules, {"torch": None, "transformers": None}))

    def refused(self, reason, *, before_step=lambda: None):
        def forbidden(*args, **kwargs):
            self.fail("unexpected native handoff")

        with self.assertRaisesRegex(ValueError, reason):
            loader.load_local_clm(
                self.model,
                self.head,
                head_factory=forbidden,
                before_step=before_step,
                progress=forbidden,
            )

    def test_separate_verified_head_and_unrelated_sibling(self):
        (self.root / "adapter_config.json").write_bytes(b"x")
        checks = []
        loader.validate_local_clm(self.model, self.head, before_step=lambda: checks.append(1))
        self.assertEqual(len(checks), 2)

    def test_colocated_head_is_still_digest_checked(self):
        self.head = self.model / "head.pt"
        self.head.write_bytes(b"h")
        loader.validate_local_clm(self.model, self.head)
        self.head.write_bytes(b"x")
        self.refused("digest mismatch")

    def test_extra_files_are_refused_before_hashing(self):
        def forbidden_read():
            self.fail("unlisted entry must fail before streaming")

        for name in (
            "tokenizer_config.json",
            "adapter_config.json",
            "model.safetensors",
            "pytorch_model.bin.index.json",
            ".hidden",
            "extra.pt",
        ):
            with self.subTest(name=name):
                (self.model / name).write_bytes(b"x")
                self.refused("unexpected CLM encoder entry", before_step=forbidden_read)
                (self.model / name).unlink()

    def test_unknown_tree_stops_at_its_top_level(self):
        subtree = self.model / "chat_templates"
        subtree.mkdir()
        (subtree / "override.jinja").write_bytes(b"t")
        self.refused("unexpected CLM encoder entry: chat_templates")

    def test_empty_directory_is_an_unreviewed_input_too(self):
        (self.model / ".cache").mkdir()
        self.refused("unexpected CLM encoder entry")

    def test_manifest_name_must_be_a_file(self):
        self.asset.unlink()
        self.asset.mkdir()
        self.refused("missing or wrong-size")

    def test_same_name_as_a_separate_head_does_not_admit_an_extra(self):
        (self.model / self.head.name).write_bytes(b"h")
        self.refused("unexpected CLM encoder entry")

    def test_cannot_grant_an_override_name_by_selecting_it_as_head(self):
        self.head = self.model / "adapter_config.json"
        self.head.write_bytes(b"h")
        self.refused("unexpected CLM encoder entry")

    def test_selected_head_in_nested_encoder_tree_is_refused(self):
        nested = self.model / "nested"
        nested.mkdir()
        self.head = nested / "head.pt"
        self.head.write_bytes(b"h")
        self.refused("unexpected CLM encoder entry: nested")

    def test_encoder_refusals_before_handoff(self):
        self.asset.write_bytes(b"b")
        self.refused("digest mismatch")
        self.asset.write_bytes(b"cc")
        self.refused("missing or wrong-size")
        self.asset.unlink()
        self.refused("missing or wrong-size")

    def test_absent_encoder_directory(self):
        self.model = self.root / "absent"
        self.refused("missing or wrong-size")

    def test_monitor_cannot_leave_a_new_override_behind(self):
        def changed():
            (self.model / "added_tokens.json").write_bytes(b"x")

        self.refused("unexpected CLM encoder entry", before_step=changed)
