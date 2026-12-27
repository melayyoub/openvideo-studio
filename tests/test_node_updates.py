from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import node_updates as nu  # noqa: E402
from patches import sam2_transformers5  # noqa: E402


def git(path: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(path), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        check=True, capture_output=True, text=True).stdout.strip()


def make_zip(files: dict[str, str]) -> bytes:
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return stream.getvalue()


class TempCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.comfyui = self.root / "ComfyUI"
        self.nodes = self.comfyui / "custom_nodes"
        self.nodes.mkdir(parents=True)
        self.report = nu.Report()


class GitNodeTests(TempCase):
    def setUp(self):
        super().setUp()
        self.upstream = self.root / "upstream"
        self.upstream.mkdir()
        git(self.upstream, "init", "-q")
        self.commit({"a.py": "one\n", "b.py": "one\n"})
        self.node = self.nodes / "node"
        git(self.root, "clone", "-q", str(self.upstream), str(self.node))
        # `git stash` needs an identity on machines without a global one.
        git(self.node, "config", "user.name", "t")
        git(self.node, "config", "user.email", "t@example.invalid")
        self.old = git(self.node, "rev-parse", "HEAD")

    def commit(self, files: dict[str, str]) -> str:
        for name, text in files.items():
            (self.upstream / name).write_text(text, encoding="utf-8")
        git(self.upstream, "add", "-A")
        git(self.upstream, "commit", "-qm", "change")
        return git(self.upstream, "rev-parse", "HEAD")

    def head(self) -> str:
        return git(self.node, "rev-parse", "HEAD")

    def test_moves_to_latest_and_keeps_unrelated_edit(self):
        (self.node / "b.py").write_text("mine\n", encoding="utf-8")
        new = self.commit({"a.py": "two\n"})
        nu.update_git_node(self.node, self.report)
        self.assertEqual(self.head(), new)
        self.assertEqual((self.node / "b.py").read_text(), "mine\n")
        self.assertEqual(self.report.attention, [])

    def test_detached_node_moves_to_latest(self):
        git(self.node, "checkout", "-q", "--detach")
        new = self.commit({"a.py": "two\n"})
        nu.update_git_node(self.node, self.report)
        self.assertEqual(self.head(), new)

    def test_clashing_edit_keeps_old_version_and_edit(self):
        (self.node / "a.py").write_text("mine\n", encoding="utf-8")
        self.commit({"a.py": "two\n"})
        nu.update_git_node(self.node, self.report)
        self.assertEqual(self.head(), self.old)
        self.assertEqual((self.node / "a.py").read_text(), "mine\n")
        self.assertEqual(git(self.node, "stash", "list"), "")
        self.assertIn("clash", self.report.attention[0])

    def test_local_commit_is_not_discarded(self):
        (self.node / "a.py").write_text("mine\n", encoding="utf-8")
        git(self.node, "commit", "-qam", "mine")
        mine = self.head()
        self.commit({"a.py": "two\n"})
        nu.update_git_node(self.node, self.report)
        self.assertEqual(self.head(), mine)
        self.assertEqual(len(self.report.attention), 1)

    def test_restores_missing_files_without_a_new_version(self):
        (self.node / "a.py").unlink()
        nu.update_git_node(self.node, self.report)
        self.assertTrue((self.node / "a.py").is_file())

    def test_pinned_revision(self):
        self.commit({"a.py": "two\n"})
        nu.update_git_node(self.node, self.report)
        nu.update_git_node(self.node, self.report, self.old)
        self.assertEqual(self.head(), self.old)

    def test_damaged_repository_never_touches_the_parent(self):
        git(self.comfyui, "init", "-q")
        damaged = self.nodes / "damaged"
        (damaged / ".git" / "objects").mkdir(parents=True)
        nu.update_git_node(damaged, self.report)
        self.assertIn("damaged", self.report.attention[0])

    def test_one_failure_does_not_stop_the_others(self):
        new = self.commit({"a.py": "two\n"})
        broken = self.nodes / "broken"
        git(self.root, "clone", "-q", str(self.upstream), str(broken))
        git(broken, "remote", "set-url", "origin", str(self.root / "gone"))
        (self.nodes / "off.disabled").mkdir()
        nu.update_nodes(self.comfyui, {"nodes": []}, self.report)
        self.assertEqual(self.head(), new)
        self.assertEqual(len(self.report.attention), 1)
        self.assertIn("broken", self.report.attention[0])


class RegistryNodeTests(TempCase):
    def setUp(self):
        super().setUp()
        self.old = {"pyproject.toml": 'name = "demo"\nversion = "1.0.0"\n', "a.py": "one\n",
                    "b.py": "one\n", "gone.py": "x\n"}
        self.new = {"pyproject.toml": 'name = "demo"\nversion = "1.1.0"\n', "a.py": "two\n", "b.py": "one\n"}
        self.node = self.nodes / "demo"
        self.node.mkdir()
        for name, text in self.old.items():
            (self.node / name).write_text(text, encoding="utf-8", newline="")
        (self.node / ".tracking").write_text("\n".join(self.old), encoding="utf-8")

    def update(self, latest: str = "1.1.0") -> None:
        answers = {
            f"{nu.REGISTRY}/nodes/demo/install": json.dumps({"version": latest, "downloadUrl": "new"}).encode(),
            f"{nu.REGISTRY}/nodes/demo/versions/1.0.0": json.dumps({"downloadUrl": "old"}).encode(),
            "old": make_zip(self.old), "new": make_zip(self.new),
        }
        with mock.patch.object(nu, "fetch", side_effect=answers.__getitem__):
            nu.update_registry_node(self.node, self.report)

    def test_updates_and_keeps_added_files_and_edits(self):
        (self.node / "mine.txt").write_text("mine")
        (self.node / "b.py").write_text("edited\n")
        self.update()
        self.assertEqual((self.node / "a.py").read_text(), "two\n")
        self.assertEqual((self.node / "b.py").read_text(), "edited\n")
        self.assertTrue((self.node / "mine.txt").is_file())
        self.assertFalse((self.node / "gone.py").exists())
        self.assertEqual(self.report.attention, [])

    def test_clash_keeps_the_installed_version(self):
        (self.node / "a.py").write_text("edited\n")
        self.update()
        self.assertEqual((self.node / "a.py").read_text(), "edited\n")
        self.assertIn('"1.0.0"', (self.node / "pyproject.toml").read_text())
        self.assertIn("clash", self.report.attention[0])

    def test_own_file_is_not_overwritten(self):
        self.new["mine.txt"] = "theirs"
        (self.node / "mine.txt").write_text("mine")
        self.update()
        self.assertEqual((self.node / "mine.txt").read_text(), "mine")
        self.assertEqual((self.node / "a.py").read_text(), "one\n")

    def test_restores_missing_file_at_the_same_version(self):
        (self.node / "a.py").unlink()
        self.update(latest="1.0.0")
        self.assertEqual((self.node / "a.py").read_text(), "one\n")

    def test_failed_write_rolls_back(self):
        real, calls = nu.write_files, []

        def fail_once(node, files):
            calls.append(1)
            if len(calls) == 1:
                real(node, {"a.py": files["a.py"]})
                raise OSError("locked")
            real(node, files)

        with mock.patch.object(nu, "write_files", side_effect=fail_once), self.assertRaises(OSError):
            self.update()
        self.assertEqual({n: (self.node / n).read_text() for n in self.old}, self.old)

    def test_archive_paths_cannot_leave_the_folder(self):
        for name in ("../x", "/x", "C:/x", "a/../../x"):
            with self.subTest(name=name), self.assertRaises(RuntimeError):
                nu.read_archive(make_zip({name: "x"}))

    def test_version_order(self):
        ordered = ["0.7.0-a1", "0.7.0", "0.7.3-a1", "1.1.5", "1.10.0"]
        self.assertEqual(sorted(reversed(ordered), key=nu.version_key), ordered)
        self.assertEqual(nu.version_key("1.2"), nu.version_key("1.2.0"))


class AssetTests(TempCase):
    def test_wrong_hash_is_not_kept(self):
        (self.nodes / "n").mkdir()
        asset = {"node": "n", "path": "x/w.bin", "url": "https://example.invalid/w", "sha256": "0" * 64}
        with mock.patch.object(nu.urllib.request, "urlopen", return_value=io.BytesIO(b"bad")):
            nu.download_assets(self.comfyui, {"assets": [asset]}, self.report)
        self.assertEqual(list((self.comfyui / "models" / "x").iterdir()), [])
        self.assertIn("sha256", self.report.attention[0])


class PackageTests(TempCase):
    rules = {
        "interchangeable": [["pip", "other-pip"]], "undeclared": {"all": []},
        "hold": {"all": [], "cuda": ["pip<1"]}, "install_without_dependencies": [],
        "skip": {"all": ["Skipped_Package"]},
    }

    def environment(self) -> nu.Environment:
        environment = nu.Environment(self.comfyui / ".venv", self.report)
        environment.python = Path(sys.executable)
        return environment

    def test_inspect(self):
        state = self.environment().inspect([
            "other-pip", "skipped-package>=1", "pip<1  # comment", "absent-one>=2",
            "win-only; python_version < '3'", "-r other.txt",
            "git+https://github.com/x/Absent-Two.git@abc123",
        ], self.rules)
        self.assertEqual(state["missing"], {
            "absent-one": "absent-one>=2",
            "absent-two": "git+https://github.com/x/Absent-Two.git@abc123"})
        self.assertEqual(len(state["kept"]), 1)
        self.assertEqual(state["hold"], ["pip<1"])

    def test_missing_packages_never_move_installed_ones(self):
        environment = self.environment()
        ok = subprocess.CompletedProcess([], 0, "", "")
        with mock.patch.object(environment, "pip", return_value=ok) as pip:
            environment.install_missing({"new": "new>=1"}, {"torch": "2.0+cu128"}, self.rules)
        self.assertEqual(pip.call_args.kwargs["constraints"], ["torch==2.0+cu128"])


    def update(self, before, wanted, installed=("torch",)):
        environment = self.environment()
        lines = {"old-gap": "old-gap", "fresh": "fresh>=1", "listed": "listed"}

        def inspect(requirements, _rules):
            return {"missing": {n: lines[n] for n in requirements}, "installed": dict.fromkeys(installed, "1"),
                    "kept": [], "damaged": {}}

        rules = {**self.rules, "undeclared": {"all": ["listed"]}}
        done = subprocess.CompletedProcess([], 0, "", "")
        with mock.patch.object(environment, "inspect", side_effect=inspect), \
                mock.patch.object(environment, "install_core") as core, \
                mock.patch.object(environment, "install_missing") as install, \
                mock.patch.object(nu, "node_requirements", return_value=wanted), \
                mock.patch.object(nu.subprocess, "run", return_value=done):
            nu.update_environment(environment, self.comfyui, rules, self.report, before)
        return core.called, set(install.call_args.args[0]) if install.called else set()

    def test_update_adds_only_what_became_necessary(self):
        self.assertEqual(self.update(["old-gap"], ["old-gap", "fresh"]), (True, {"fresh", "listed"}))

    def test_new_environment_gets_everything(self):
        self.assertEqual(self.update(None, ["old-gap", "fresh"]), (True, {"old-gap", "fresh", "listed"}))

    def test_environment_without_torch_is_left_alone(self):
        self.assertEqual(self.update(["old-gap"], ["fresh"], installed=()), (False, set()))


class ServerTests(TempCase):
    def test_match_servers(self):
        base = str(self.comfyui)
        rows = [
            ["1", rf"{base}\.venv\Scripts\python.exe", "python worker_entry.py"],
            ["2", r"C:\Python\python.exe", rf'"{base}\.venv-rocm\Scripts\python.exe" other.py'],
            ["3", r"C:\Python\python.exe", "python main.py"],
            ["4", rf"{base}2\.venv\Scripts\python.exe", "python main.py"],
            ["5", rf"{base}\.venv\Scripts\python.exe", r"python C:\Users\x\.vscode\extensions\lsp_server.py"],
        ]
        self.assertEqual(nu.match_servers(rows, self.comfyui), ["1 worker_entry.py", "2 other.py"])


class Sam2PatchTests(TempCase):
    def test_patches_once(self):
        path = self.nodes / "ComfyUI-SAM2/local_groundingdino/models/GroundingDINO/bertwarper.py"
        path.parent.mkdir(parents=True)
        path.write_text(
            "class W(nn.Module):\n    def __init__(self, bert_model):\n        self.x = 1"
            + sam2_transformers5.INIT_OLD + "\n    def forward(self, input_ids=None):\n"
            + sam2_transformers5.BODY_START + " is not None else 1\n        )\n        return self.old\n\n\n"
            + sam2_transformers5.BODY_END + "\n    pass\n", encoding="utf-8")
        self.assertTrue(sam2_transformers5.repair_sam2(self.comfyui))
        self.assertFalse(sam2_transformers5.repair_sam2(self.comfyui))
        text = path.read_text(encoding="utf-8")
        self.assertNotIn("get_extended_attention_mask", text)
        self.assertIn("TextEncoderShell", text)


if __name__ == "__main__":
    unittest.main()
