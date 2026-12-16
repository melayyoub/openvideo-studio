"""Boundary and CLI integration tests for the public port contract."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import types
import unittest
import unittest.mock
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

import wan2_cli  # noqa: E402
from wan2_cli import (  # noqa: E402
    REQUIREMENTS_STAMP,
    backend_arguments,
    ensure_comfyui_requirements,
    gfx_for_adapter,
    resolve_checkout_path,
    venv_site_packages,
)
from wan2_cli_args import (  # noqa: E402
    DEVICE_PORTS,
    GATEWAY_PORT,
    MAX_PORT,
    MIN_PORT,
    comfyui_port,
    model_repository,
    model_revision,
    port_number,
)


class RocmDeviceTests(unittest.TestCase):
    def test_cuda_request_from_rocm_uses_cuda_environment_and_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "ComfyUI").mkdir()
            (root / "ComfyUI" / "main.py").touch()
            cuda_python = root / "ComfyUI" / ".venv-cuda" / "python.exe"
            with (unittest.mock.patch.dict(os.environ, {}, clear=True),
                  unittest.mock.patch.object(sys, "argv", ["wan2_cli.py", "start", "--path", str(root), "--device", "gpu"]),
                  unittest.mock.patch.object(wan2_cli.importlib, "import_module", side_effect=ImportError),
                  unittest.mock.patch.object(wan2_cli, "cuda_available", return_value=False),
                  unittest.mock.patch.object(wan2_cli, "rocm_available", return_value=True),
                  unittest.mock.patch.object(wan2_cli, "cuda_is_blackwell", return_value=False),
                  unittest.mock.patch.object(wan2_cli, "ensure_backend_venv", return_value=cuda_python) as ensure,
                  unittest.mock.patch.object(wan2_cli, "ensure_comfyui_requirements"),
                  unittest.mock.patch.object(wan2_cli, "run_checked"),
                  unittest.mock.patch.object(wan2_cli, "stop_running_comfyui"),
                  unittest.mock.patch.object(wan2_cli, "port_in_use", return_value=False),
                  unittest.mock.patch.object(wan2_cli, "windows_memory_status", return_value=None),
                  unittest.mock.patch.object(wan2_cli.subprocess, "call", return_value=0) as call,
                  self.assertRaises(SystemExit)):
                wan2_cli.main()
            ensure.assert_called_once_with("cuda", root / "ComfyUI")
            command = call.call_args.args[0]
            self.assertEqual(command[0], str(cuda_python))
            self.assertNotIn("--use-pytorch-cross-attention", command)
            self.assertNotIn("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", call.call_args.kwargs["env"])

    def test_rocm_is_not_mistaken_for_cuda(self):
        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True),
                                      version=types.SimpleNamespace(cuda=None, hip="7.2"))
        with unittest.mock.patch.dict(sys.modules, {"torch": torch}):
            self.assertFalse(wan2_cli.cuda_available())
            self.assertTrue(wan2_cli.rocm_available())
        torch.version.cuda, torch.version.hip = "12.8", None
        with unittest.mock.patch.dict(sys.modules, {"torch": torch}):
            self.assertTrue(wan2_cli.cuda_available())
            self.assertFalse(wan2_cli.rocm_available())

    def test_selects_gpu_with_most_compute_units(self):
        result = subprocess.CompletedProcess([], 0, '[[1, "integrated"], [42, "Radeon"]]\n', '')
        with unittest.mock.patch.object(wan2_cli.subprocess, "run", return_value=result):
            self.assertEqual(wan2_cli.rocm_device_arguments(Path("python"), [], {}),
                             ["--cuda-device", "1"])

    def test_respects_explicit_selection(self):
        with unittest.mock.patch.object(wan2_cli.subprocess, "run") as run:
            self.assertEqual(wan2_cli.rocm_device_arguments(Path("python"), ["--cuda-device=0"], {}), [])
            self.assertEqual(wan2_cli.rocm_device_arguments(Path("python"), [], {"HIP_VISIBLE_DEVICES": "0"}), [])
            run.assert_not_called()


class PortNumberTests(unittest.TestCase):
    def test_accepts_inclusive_boundaries(self) -> None:
        self.assertEqual(port_number(str(MIN_PORT)), MIN_PORT)
        self.assertEqual(port_number(str(MAX_PORT)), MAX_PORT)

    def test_comfyui_ports_never_take_the_gateway_port(self) -> None:
        self.assertEqual(GATEWAY_PORT, 8188)
        self.assertEqual(DEVICE_PORTS, {"rocm": 8189, "cuda": 8190, "other": 8191})
        self.assertEqual(comfyui_port("8189"), 8189)
        with self.assertRaisesRegex(argparse.ArgumentTypeError, "reserved for the MultiAIUI gateway"):
            comfyui_port("8188")

    def test_rejects_values_outside_boundaries_and_non_integer_input(self) -> None:
        for value in ("0", "65536", "not-a-port"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    argparse.ArgumentTypeError, "1 through 65535"
                ):
                    port_number(value)


class CheckoutPathTests(unittest.TestCase):
    def test_default_checkout_is_scoped_to_project_root(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            self.assertEqual(resolve_checkout_path("", root), root / "ComfyUI")

    def test_relative_override_is_scoped_to_project_root(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            self.assertEqual(
                resolve_checkout_path("checkouts/custom", root),
                root / "checkouts" / "custom",
            )

    def test_absolute_override_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkout = Path(temporary_directory).resolve()
            self.assertEqual(resolve_checkout_path(str(checkout), Path.cwd()), checkout)


class RocmArchitectureTests(unittest.TestCase):
    def test_maps_supported_radeon_cards_to_their_wheel_index(self) -> None:
        for name, gfx in (
            ("AMD Radeon RX 7900 XT", "gfx110X-dgpu"),
            ("AMD Radeon RX 9070 XT", "gfx120X-all"),
            ("AMD Radeon RX 6800", "gfx103X-dgpu"),
            ("AMD Radeon RX 5700 XT", "gfx101X-dgpu"),
            ("AMD Radeon Pro W7900", "gfx110X-dgpu"),
        ):
            with self.subTest(adapter=name):
                self.assertEqual(gfx_for_adapter(name), gfx)

    def test_rejects_adapters_without_a_rocm_build(self) -> None:
        for name in ("NVIDIA GeForce RTX 5090", "AMD Radeon RX 580", "Intel Iris Xe"):
            with self.subTest(adapter=name):
                self.assertIsNone(gfx_for_adapter(name))


class SitePackagesDiscoveryTests(unittest.TestCase):
    def test_finds_site_packages_in_both_venv_layouts(self) -> None:
        for layout in ("Lib/site-packages", "lib/python3.12/site-packages"):
            with self.subTest(layout=layout):
                with tempfile.TemporaryDirectory() as temporary_directory:
                    venv = Path(temporary_directory)
                    (venv / "pyvenv.cfg").write_text("", encoding="utf-8")
                    expected = venv / layout
                    expected.mkdir(parents=True)
                    self.assertEqual(venv_site_packages(venv), expected)

    def test_ignores_directories_that_are_not_virtual_environments(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            plain = Path(temporary_directory)
            (plain / "Lib" / "site-packages").mkdir(parents=True)
            self.assertIsNone(venv_site_packages(plain))


class BackendArgumentTests(unittest.TestCase):
    def test_rocm_attention_default_survives_other_extra_arguments(self) -> None:
        self.assertEqual(
            backend_arguments(["--reserve-vram", "6"], rocm=True),
            [
                "--use-pytorch-cross-attention",
                "--enable-manager",
                "--reserve-vram",
                "6",
            ],
        )

    def test_an_explicit_attention_choice_replaces_the_rocm_default(self) -> None:
        self.assertEqual(
            backend_arguments(["--use-split-cross-attention"], rocm=True),
            ["--enable-manager", "--use-split-cross-attention"],
        )

    def test_no_attention_default_is_added_off_rocm(self) -> None:
        self.assertEqual(backend_arguments([], rocm=False), ["--enable-manager"])
        self.assertEqual(
            backend_arguments(["--reserve-vram", "6"], rocm=False),
            ["--enable-manager", "--reserve-vram", "6"],
        )

    def test_the_manager_is_enabled_on_every_backend(self) -> None:
        for rocm in (True, False):
            self.assertIn("--enable-manager", backend_arguments([], rocm=rocm))

    def test_an_explicit_manager_flag_is_not_duplicated(self) -> None:
        self.assertEqual(
            backend_arguments(["--enable-manager-legacy-ui"], rocm=False),
            ["--enable-manager-legacy-ui"],
        )
        self.assertEqual(
            backend_arguments(["--enable-manager"], rocm=False),
            ["--enable-manager"],
        )

    def test_visibility_values_that_hide_every_gpu(self) -> None:
        for value in ("-1", "", " -1 ", "-1,0"):
            self.assertTrue(wan2_cli.hides_every_gpu(value), value)
        for value in ("0", "1", "0,1", "GPU-1234"):
            self.assertFalse(wan2_cli.hides_every_gpu(value), value)

    def test_reveal_hidden_gpus_drops_only_hiding_variables(self) -> None:
        environ = {"CUDA_VISIBLE_DEVICES": "-1", "HIP_VISIBLE_DEVICES": "0", "PATH": "x"}
        self.assertEqual(wan2_cli.reveal_hidden_gpus(environ), ["CUDA_VISIBLE_DEVICES"])
        self.assertEqual(environ, {"HIP_VISIBLE_DEVICES": "0", "PATH": "x"})

    def test_pinned_memory_is_disabled_on_low_memory_hosts(self) -> None:
        self.assertEqual(
            backend_arguments([], rocm=False, low_memory=True),
            ["--disable-pinned-memory", "--enable-manager"],
        )
        self.assertEqual(backend_arguments([], rocm=False), ["--enable-manager"])

    def test_an_explicit_pinned_memory_flag_is_not_duplicated(self) -> None:
        self.assertEqual(
            backend_arguments(["--disable-pinned-memory"], rocm=False, low_memory=True),
            ["--enable-manager", "--disable-pinned-memory"],
        )

    def test_pinned_memory_risk_follows_installed_ram(self) -> None:
        gib = 1024**3
        small = {"total_ram": 32 * gib, "available_ram": 8 * gib,
                 "commit_limit": 96 * gib, "available_commit": 64 * gib}
        large = dict(small, total_ram=64 * gib)
        with unittest.mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OVS_PINNED_MEMORY", None)
            os.environ.pop("CUSTOM_WAN_PINNED_MEMORY", None)
            self.assertTrue(wan2_cli.pinned_memory_is_risky(small))
            self.assertFalse(wan2_cli.pinned_memory_is_risky(large))
            self.assertFalse(wan2_cli.pinned_memory_is_risky(None))
            os.environ["OVS_PINNED_MEMORY"] = "1"
            self.assertFalse(wan2_cli.pinned_memory_is_risky(small))

    def test_memory_warnings_flag_low_commit_and_ram(self) -> None:
        gib = 1024**3
        healthy = {"total_ram": 32 * gib, "available_ram": 8 * gib,
                   "commit_limit": 128 * gib, "available_commit": 64 * gib}
        self.assertEqual(wan2_cli.memory_warnings(healthy), [])
        self.assertEqual(wan2_cli.memory_warnings(None), [])
        starved = dict(healthy, available_ram=gib // 2, available_commit=20 * gib)
        self.assertEqual(len(wan2_cli.memory_warnings(starved)), 2)

    def test_cuda_malloc_is_disabled_on_blackwell(self) -> None:
        self.assertEqual(
            backend_arguments([], rocm=False, blackwell=True),
            ["--disable-cuda-malloc", "--disable-async-offload", "--enable-manager"],
        )

    def test_cuda_malloc_default_is_not_added_off_blackwell(self) -> None:
        self.assertEqual(
            backend_arguments([], rocm=False, blackwell=False),
            ["--enable-manager"],
        )

    def test_an_explicit_cuda_malloc_choice_replaces_the_blackwell_default(self) -> None:
        self.assertEqual(
            backend_arguments(["--cuda-malloc"], rocm=False, blackwell=True),
            ["--disable-async-offload", "--enable-manager", "--cuda-malloc"],
        )
        self.assertEqual(
            backend_arguments(["--disable-cuda-malloc"], rocm=False, blackwell=True),
            ["--disable-async-offload", "--enable-manager", "--disable-cuda-malloc"],
        )

    def test_explicit_offload_choices_preserve_the_allocator_default(self) -> None:
        for choice in (["--async-offload", "3"], ["--async-offload=3"], ["--disable-async-offload"]):
            with self.subTest(choice=choice):
                self.assertEqual(
                    backend_arguments(choice, rocm=False, blackwell=True),
                    ["--disable-cuda-malloc", "--enable-manager", *choice],
                )

    def test_blackwell_probe_uses_the_selected_interpreter(self) -> None:
        selected_python = REPOSITORY_ROOT / "alternate-venv" / "python.exe"
        with unittest.mock.patch.object(wan2_cli.subprocess, "run") as run:
            for returncode in (0, 1):
                run.return_value.returncode = returncode
                self.assertEqual(wan2_cli.cuda_is_blackwell(selected_python), returncode == 0)
                self.assertEqual(run.call_args.args[0][0], str(selected_python))

    def test_legacy_trellis_gets_the_numba_python_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            comfyui = Path(temporary_directory) / "ComfyUI"
            (comfyui / "custom_nodes" / "ComfyUI_TRELLIS").mkdir(parents=True)
            with (
                unittest.mock.patch.dict(os.environ, {}, clear=True),
                unittest.mock.patch.object(wan2_cli.sys, "version_info", (3, 10, 11)),
            ):
                environment = wan2_cli.launch_environment(comfyui)
            self.assertEqual(environment["NUMBA_DISABLE_JIT"], "1")

            with (
                unittest.mock.patch.dict(
                    os.environ, {"NUMBA_DISABLE_JIT": "0"}, clear=True
                ),
                unittest.mock.patch.object(wan2_cli.sys, "version_info", (3, 10, 11)),
            ):
                environment = wan2_cli.launch_environment(comfyui)
            self.assertEqual(environment["NUMBA_DISABLE_JIT"], "0")

    def test_windows_blackwell_defaults_reach_the_comfyui_process(self) -> None:
        # Exercise main: testing backend_arguments alone missed the disabled
        # hardware probe, so the existing safeguard never reached ComfyUI.
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "ComfyUI").mkdir()
            (root / "ComfyUI" / "main.py").touch()
            with (
                unittest.mock.patch.dict(os.environ, {}, clear=True),
                unittest.mock.patch.object(sys, "argv", ["wan2_cli.py", "start", "--path", str(root), "--device", "gpu"]),
                unittest.mock.patch.object(sys, "platform", "win32"),
                unittest.mock.patch.object(wan2_cli.importlib, "import_module", side_effect=ImportError),
                unittest.mock.patch.object(wan2_cli, "cuda_available", return_value=True),
                unittest.mock.patch.object(wan2_cli, "rocm_available", return_value=False),
                unittest.mock.patch.object(wan2_cli, "cuda_is_blackwell", return_value=True) as probe,
                unittest.mock.patch.object(wan2_cli, "ensure_comfyui_requirements"),
                unittest.mock.patch.object(wan2_cli, "run_checked"),
                unittest.mock.patch.object(wan2_cli, "stop_running_comfyui"),
                unittest.mock.patch.object(wan2_cli, "port_in_use", return_value=False),
                unittest.mock.patch.object(wan2_cli, "windows_memory_status", return_value=None),
                unittest.mock.patch.object(wan2_cli.subprocess, "call", return_value=0) as launch,
                self.assertRaises(SystemExit) as exited,
            ):
                wan2_cli.main()
            self.assertEqual(exited.exception.code, 0)
            command = launch.call_args.args[0]
            self.assertEqual(command[command.index("--port") + 1], str(DEVICE_PORTS["cuda"]))
            probe.assert_called_once_with(Path(sys.executable))
            self.assertIn("--disable-cuda-malloc", launch.call_args.args[0])
            self.assertIn("--disable-async-offload", launch.call_args.args[0])


class RequirementsDriftTests(unittest.TestCase):
    """A stale environment is the failure that broke startup twice."""

    def build_layout(self, base: Path, requirements: str) -> tuple[Path, Path]:
        comfyui = base / "ComfyUI"
        (comfyui / "custom_nodes").mkdir(parents=True)
        (comfyui / "requirements.txt").write_text(requirements, encoding="utf-8")
        venv = comfyui / ".venv"
        (venv / "Lib" / "site-packages").mkdir(parents=True)
        (venv / "pyvenv.cfg").write_text("", encoding="utf-8")
        (venv / "pip-constraints.txt").write_text("torch==2.11.0\n", encoding="utf-8")
        return comfyui, venv / "Scripts" / "python.exe"

    def install_calls(self, comfyui: Path, python_path: Path) -> list[list[str]]:
        calls: list[list[str]] = []
        original = wan2_cli.run_checked
        wan2_cli.run_checked = calls.append
        try:
            ensure_comfyui_requirements(python_path, comfyui)
        finally:
            wan2_cli.run_checked = original
        return calls

    def test_reinstalls_and_stamps_when_requirements_are_unseen(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            comfyui, python_path = self.build_layout(
                Path(temporary_directory), "comfy-kitchen==0.2.31\n"
            )
            calls = self.install_calls(comfyui, python_path)
            self.assertEqual(len(calls), 1, calls)
            self.assertIn("-r", calls[0])
            self.assertIn("-c", calls[0])
            self.assertTrue((python_path.parent.parent / REQUIREMENTS_STAMP).exists())

    def test_skips_reinstall_when_the_stamp_still_matches(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            comfyui, python_path = self.build_layout(
                Path(temporary_directory), "comfy-kitchen==0.2.31\n"
            )
            self.install_calls(comfyui, python_path)
            self.assertEqual(self.install_calls(comfyui, python_path), [])

    def test_reinstalls_after_the_checkout_changes_its_pins(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            comfyui, python_path = self.build_layout(
                Path(temporary_directory), "comfy-kitchen==0.2.31\n"
            )
            self.install_calls(comfyui, python_path)
            (comfyui / "requirements.txt").write_text(
                "comfy-kitchen==0.2.32\n", encoding="utf-8"
            )
            self.assertEqual(len(self.install_calls(comfyui, python_path)), 1)


class ModelSourceValidationTests(unittest.TestCase):
    def test_accepts_portable_repository_and_revision_values(self) -> None:
        self.assertEqual(model_repository("owner/model-name"), "owner/model-name")
        self.assertEqual(model_revision("refs/reviewed-v1"), "refs/reviewed-v1")

    def test_rejects_url_or_code_shaped_model_values(self) -> None:
        for value in (
            "https://example.invalid/model",
            "owner/model/extra",
            "owner model",
        ):
            with self.subTest(repository=value):
                with self.assertRaises(argparse.ArgumentTypeError):
                    model_repository(value)
        for value in ("../main", "main'''", "/main", "main/"):
            with self.subTest(revision=value):
                with self.assertRaises(argparse.ArgumentTypeError):
                    model_revision(value)


class LauncherPortTests(unittest.TestCase):
    def run_cli(
        self,
        script: str,
        *arguments: str,
        environment: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        if script == "wan2_cli.py":
            # Port tests must never stop a real ComfyUI server on this machine.
            command = [sys.executable, "-c", (
                "import wan2_cli; from unittest.mock import patch; "
                "patcher = patch.object(wan2_cli, 'stop_running_comfyui'); "
                "patcher.start(); wan2_cli.main()"
            ), *arguments]
        else:
            command = [sys.executable, str(REPOSITORY_ROOT / script), *arguments]
        return subprocess.run(
            command,
            cwd=REPOSITORY_ROOT,
            env=environment,
            capture_output=True,
            check=False,
            text=True,
        )

    def assert_port_error(self, result: subprocess.CompletedProcess[str]) -> None:
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("1 through 65535", result.stderr)

    def test_windows_start_stops_existing_comfyui_server_trees(self) -> None:
        comfyui_dir = Path("validation-checkout") / "ComfyUI"
        with (
            unittest.mock.patch.object(wan2_cli.os, "name", "nt"),
            unittest.mock.patch.object(wan2_cli.subprocess, "run") as run,
        ):
            wan2_cli.stop_running_comfyui(comfyui_dir, 8189)
        command = run.call_args.args[0]
        self.assertTrue(command[0].lower().endswith("powershell.exe"))
        self.assertEqual(command[1:3], ["-NoProfile", "-Command"])
        self.assertIn("Get-CimInstance Win32_Process", command[3])
        self.assertIn(str(comfyui_dir.resolve()), command[3])
        self.assertIn("--port(?:\\s+|=)8189", command[3])
        # The MultiAIUI gateway's own workers share the checkout and port; never stop them.
        self.assertIn("-notmatch '(?i)worker_entry[.]py'", command[3])
        self.assertIn("taskkill.exe /PID", command[3])
        self.assertIn("/T /F", command[3])
        self.assertIn("Stop-Process -Id", command[3])

    def test_rocm_environment_probe_uses_package_metadata(self) -> None:
        self.assertIn("importlib.metadata", wan2_cli.BACKEND_PROBES["rocm"])
        self.assertIn("+rocm", wan2_cli.BACKEND_PROBES["rocm"])
        self.assertNotIn("import torch", wan2_cli.BACKEND_PROBES["rocm"])

    def test_lightweight_launcher_accepts_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            base = Path(temporary_directory)
            comfyui = base / "ComfyUI"
            comfyui.mkdir()
            (comfyui / "main.py").write_text("", encoding="utf-8")

            for value in (str(MIN_PORT), str(MAX_PORT)):
                with self.subTest(value=value):
                    result = self.run_cli(
                        "wan2_cli.py",
                        "start",
                        "--path",
                        str(base),
                        "--device",
                        "cpu",
                        "--port",
                        value,
                    )
                    self.assertEqual(
                        result.returncode, 0, result.stdout + result.stderr
                    )

    def test_lightweight_launcher_rejects_out_of_range_cli_ports(self) -> None:
        for value in ("0", "65536"):
            with self.subTest(value=value):
                result = self.run_cli("wan2_cli.py", "start", "--port", value)
                self.assert_port_error(result)

    def test_lightweight_launcher_validates_environment_default(self) -> None:
        environment = os.environ.copy()
        environment["CUSTOM_WAN_COMFYUI_PORT"] = "65536"
        result = self.run_cli("wan2_cli.py", "start", environment=environment)
        self.assert_port_error(result)

    def test_installer_launcher_accepts_boundaries(self) -> None:
        for value in (str(MIN_PORT), str(MAX_PORT)):
            with self.subTest(value=value):
                result = self.run_cli(
                    "wan2_installer.py",
                    "start",
                    "--dry-run",
                    "--port",
                    value,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_installer_launcher_rejects_out_of_range_ports(self) -> None:
        for value in ("0", "65536"):
            with self.subTest(value=value):
                result = self.run_cli(
                    "wan2_installer.py",
                    "start",
                    "--dry-run",
                    "--port",
                    value,
                )
                self.assert_port_error(result)


if __name__ == "__main__":
    unittest.main()
