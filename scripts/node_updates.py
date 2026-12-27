#!/usr/bin/env python3
"""Keep custom nodes, their packages and their weights current and complete.

Used by wan2_installer.py on every install and by `npm run update`. Standard
library only. Rules that keep an existing setup safe:

- a node with local edits keeps them; if they clash with the new version the
  node stays on its old version and is reported,
- a package that is already installed is never moved by a node's requirements,
- a node, package or file that fails is reported and the rest continues.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = "https://api.comfy.org"
NAME = re.compile(r"[A-Za-z0-9._-]+")
# patches/repair_custom_nodes.py edits these after each update, so their edits
# are ours and the new version may replace them.
SELF_PATCHED = {
    "ComfyUI-SAM2", "comfyui-ollama-describer", "comfyui-pixal3d", "comfyui-loop", "comfystereo",
}


class Report:
    def __init__(self):
        self.changed: list[str] = []
        self.attention: list[str] = []

    def change(self, text: str) -> None:
        self.changed.append(text)
        print(f"[update] {text}", flush=True)

    def warn(self, text: str) -> None:
        self.attention.append(text)
        print(f"[update] ATTENTION: {text}", flush=True)


# ------------------------------ helpers ---------------------------------------


def git(path: Path, *args: str, check: bool = True, timeout: int = 300) -> str:
    result = subprocess.run(
        ["git", "-C", str(path), *args], capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"},
    )
    if check and result.returncode != 0:
        detail = (result.stderr or result.stdout).strip().splitlines()
        raise RuntimeError(f"git {args[0]}: {detail[-1] if detail else result.returncode}")
    return result.stdout.strip() if result.returncode == 0 else ""


def fetch(url: str) -> bytes:
    if not url.startswith("https://"):
        raise RuntimeError(f"refusing a non-HTTPS download: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "comfyui-node-updater"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def version_key(version: str) -> tuple:
    """Order 1.2 == 1.2.0 and 0.7.0-a1 < 0.7.0."""
    release, _, pre = version.strip().lstrip("v").partition("-")
    numbers = [int(n) for n in re.findall(r"\d+", release)]
    while numbers and numbers[-1] == 0:
        numbers.pop()
    pre_key = [(0, int(p), "") if p.isdigit() else (1, 0, p) for p in re.findall(r"\d+|[a-z]+", pre.lower())]
    return tuple(numbers), not pre, pre_key


def project_field(node: Path, field: str) -> str | None:
    try:
        text = (node / "pyproject.toml").read_text(encoding="utf-8")
    except OSError:
        return None
    match = re.search(rf"^{field}\s*=\s*[\"']([^\"']+)[\"']", text, re.M)
    return match.group(1) if match else None


# ------------------------------ git nodes -------------------------------------


def update_git_node(node: Path, report: Report, revision: str | None = None) -> None:
    """Move a cloned node to its upstream default branch (or `revision`)."""
    top = git(node, "rev-parse", "--show-toplevel", check=False)
    if not top or Path(top).resolve() != node.resolve():
        # git would otherwise walk up and act on the ComfyUI checkout itself.
        report.warn(f"{node.name}: its .git folder is damaged; it cannot be updated until it is cloned again")
        return
    missing = git(node, "ls-files", "--deleted", "-z").split("\0")
    missing = [name for name in missing if name]
    if missing:
        subprocess.run(["git", "-C", str(node), "checkout-index", "-z", "--stdin"],
                       input="\0".join(missing), text=True, encoding="utf-8", check=True, capture_output=True)
        report.change(f"{node.name}: restored {len(missing)} missing files")

    old = git(node, "rev-parse", "HEAD")
    if revision:
        git(node, "fetch", "origin", revision, check=False)
        target = git(node, "rev-parse", f"{revision}^{{commit}}")
    else:
        git(node, "fetch", "origin", "HEAD")
        target = git(node, "rev-parse", "FETCH_HEAD")
    if old == target:
        return
    if not revision and subprocess.run(
        ["git", "-C", str(node), "merge-base", "--is-ancestor", old, target], capture_output=True
    ).returncode != 0:
        report.warn(f"{node.name}: has commits that are not upstream; kept at {old[:9]}")
        return

    edited = bool(git(node, "diff", "--numstat", "HEAD"))
    stashed = False
    if git(node, "status", "--porcelain", "--untracked-files=no"):
        # Also taken for files that differ only in line endings, which block a merge.
        before = git(node, "rev-parse", "-q", "--verify", "refs/stash", check=False)
        git(node, "stash", "push", "--message", f"custom-wan-update-{datetime.now():%Y%m%d-%H%M%S}")
        stashed = git(node, "rev-parse", "-q", "--verify", "refs/stash", check=False) != before
    try:
        if git(node, "symbolic-ref", "-q", "HEAD", check=False) and not revision:
            git(node, "merge", "--ff-only", target)
        else:
            git(node, "checkout", "--detach", target)
        if (node / ".gitmodules").is_file():
            git(node, "submodule", "update", "--init", "--recursive", timeout=900)
    except Exception:
        if stashed:
            git(node, "stash", "pop", check=False)
        raise
    if stashed and not edited:
        git(node, "stash", "drop")
    elif stashed:
        popped = subprocess.run(["git", "-C", str(node), "stash", "pop"], capture_output=True).returncode == 0
        if not popped and node.name in SELF_PATCHED:
            # The repair step patches the new version; the old edits stay in the stash.
            git(node, "reset", "--hard", target)
        elif not popped:
            # A failed pop keeps the stash, so the old state can be rebuilt exactly.
            git(node, "reset", "--hard", old)
            git(node, "stash", "pop")
            report.warn(f"{node.name}: local edits clash with {target[:9]}; kept at {old[:9]} with the edits")
            return
    report.change(f"{node.name}: {old[:9]} -> {target[:9]}")


# ------------------------------ registry nodes --------------------------------


def read_archive(data: bytes) -> dict[str, bytes]:
    """Return {relative path: content}, refusing paths that leave the folder."""
    files: dict[str, bytes] = {}
    if zipfile.is_zipfile(io.BytesIO(data)):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            files = {i.filename: archive.read(i) for i in archive.infolist() if not i.is_dir()}
    else:
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            files = {m.name: archive.extractfile(m).read() for m in archive.getmembers() if m.isfile()}
    clean = {}
    for name, content in files.items():
        path = PurePosixPath(name.replace("\\", "/"))
        if path.is_absolute() or ".." in path.parts or ":" in name:
            raise RuntimeError(f"unsafe path in archive: {name}")
        clean[str(path)] = content
    if not clean:
        raise RuntimeError("empty archive")
    return clean


def same_content(path: Path, content: bytes) -> bool:
    data = path.read_bytes()
    return data == content or data.replace(b"\r\n", b"\n") == content.replace(b"\r\n", b"\n")


def write_files(node: Path, files: dict[str, bytes]) -> None:
    for name, content in files.items():
        path = node / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def update_registry_node(node: Path, report: Report) -> None:
    identifier, installed = project_field(node, "name"), project_field(node, "version")
    if not identifier or not installed or not NAME.fullmatch(identifier):
        report.warn(f"{node.name}: no name and version in pyproject.toml; not updated")
        return
    base = f"{REGISTRY}/nodes/{urllib.parse.quote(identifier)}"
    latest = json.loads(fetch(f"{base}/install"))
    tracked = [n.strip() for n in (node / ".tracking").read_text(encoding="utf-8").splitlines() if n.strip()]
    missing = [n for n in tracked if not (node / n).exists()]
    newer = version_key(latest["version"]) > version_key(installed)
    if not missing and not newer:
        return

    try:
        current = json.loads(fetch(f"{base}/versions/{urllib.parse.quote(installed)}"))
        old_files = read_archive(fetch(current["downloadUrl"]))
    except Exception as error:
        report.warn(f"{node.name}: version {installed} is not in the registry ({error}); left as it is")
        return
    lost = {n: c for n, c in old_files.items() if not (node / n).exists()}
    if lost:
        write_files(node, lost)
        report.change(f"{node.name}: restored {len(lost)} missing files")
    if not newer:
        return

    new_files = read_archive(fetch(latest["downloadUrl"]))
    keep: set[str] = set()
    if identifier not in SELF_PATCHED:
        for name, content in old_files.items():
            if same_content(node / name, content):
                continue
            if name in new_files and new_files[name] != content:
                report.warn(f"{node.name}: local edits in {name} clash with {latest['version']}; kept at {installed}")
                return
            keep.add(name)
    # Files a user added must survive too, unless they are identical.
    for name, content in new_files.items():
        if name not in old_files and (node / name).is_file() and not same_content(node / name, content):
            report.warn(f"{node.name}: your own {name} would be replaced by {latest['version']}; kept at {installed}")
            return

    if identifier in SELF_PATCHED:
        # Mostly our own patches, but keep a copy in case the owner edited too.
        edits = {n: (node / n).read_bytes() for n, c in old_files.items() if not same_content(node / n, c)}
        write_files(node.parent.parent / "user" / "custom-wan-replaced" / f"{node.name}-{installed}", edits)
    touched = (set(old_files) | set(new_files) | {".tracking"}) - keep
    backup = {n: (node / n).read_bytes() for n in touched if (node / n).is_file()}
    try:
        for name in set(old_files) - set(new_files) - keep:
            (node / name).unlink(missing_ok=True)
        write_files(node, {n: c for n, c in new_files.items() if n not in keep})
        (node / ".tracking").write_text("\n".join(sorted(new_files)), encoding="utf-8")
    except Exception:
        for name in touched - set(backup):
            (node / name).unlink(missing_ok=True)
        write_files(node, backup)
        raise
    report.change(f"{node.name}: {installed} -> {latest['version']}")


# ------------------------------ all nodes -------------------------------------


def update_nodes(comfyui: Path, manifest: dict, report: Report, pinned: bool = False,
                 with_manager: bool = False) -> None:
    custom_nodes = comfyui / "custom_nodes"
    custom_nodes.mkdir(parents=True, exist_ok=True)
    curated = {}
    for entry in manifest["nodes"]:
        if (not NAME.fullmatch(entry["name"])
                or not re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+\.git", entry["repository"])
                or not re.fullmatch(r"[0-9a-f]{7,40}", entry["revision"])):
            raise ValueError(f"Invalid entry in config/nodes.json: {entry['name']}")
        curated[entry["name"]] = entry
    wanted = [(e["name"], e["repository"]) for e in curated.values()]
    if with_manager:
        wanted.append(("ComfyUI-Manager", "https://github.com/Comfy-Org/ComfyUI-Manager.git"))
    for name, repository in wanted:
        path = custom_nodes / name
        if not path.exists() and not (custom_nodes / f"{name}.disabled").exists():
            result = subprocess.run(["git", "clone", "--recurse-submodules", repository, str(path)],
                                    capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(f"Could not clone the required node {name}: {result.stderr.strip()[-300:]}")
            report.change(f"{name}: installed")

    def one(node: Path) -> None:
        try:
            if (node / ".git").exists():
                revision = curated[node.name]["revision"] if pinned and node.name in curated else None
                if not pinned or revision:
                    update_git_node(node, report, revision)
            elif (node / ".tracking").is_file() and not pinned:
                update_registry_node(node, report)
        except Exception as error:
            report.warn(f"{node.name}: not updated ({error})")

    # Links point at folders that belong to other projects.
    nodes = [p for p in sorted(custom_nodes.iterdir())
             if p.is_dir() and not p.is_symlink() and not is_junction(p)
             and not p.name.endswith(".disabled") and p.name != "__pycache__"]
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(one, nodes))


def is_junction(path: Path) -> bool:
    return bool(getattr(path.lstat(), "st_file_attributes", 0) & 0x400)


# ------------------------------ node weights ----------------------------------


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_assets(comfyui: Path, manifest: dict, report: Report) -> None:
    """Fetch weights that nodes would otherwise download inside a workflow."""
    models = (comfyui / "models").resolve()
    for asset in manifest["assets"]:
        target = models / asset["path"]
        if not (comfyui / "custom_nodes" / asset["node"]).is_dir() or target.is_file():
            continue
        if not target.resolve().is_relative_to(models) or not asset["url"].startswith("https://"):
            raise ValueError(f"Unsafe entry in config/node-assets.json: {asset['path']}")
        part = target.with_name(target.name + ".part")
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            request = urllib.request.Request(asset["url"], headers={"User-Agent": "comfyui-node-updater"})
            with urllib.request.urlopen(request, timeout=120) as response, part.open("wb") as stream:
                shutil.copyfileobj(response, stream, 1 << 20)
            if file_sha256(part) != asset["sha256"]:
                raise RuntimeError("sha256 mismatch")
            part.replace(target)
            report.change(f"downloaded models/{asset['path']}")
        except Exception as error:
            part.unlink(missing_ok=True)
            report.warn(f"models/{asset['path']}: not downloaded ({error})")


# ------------------------------ packages --------------------------------------

# Runs inside the environment being checked, with pip's vendored packaging.
INSPECT = r'''
import importlib.metadata as md, json, re, sys
from pathlib import Path
from pip._vendor.packaging.requirements import Requirement
from pip._vendor.packaging.utils import canonicalize_name as canon
job = json.load(sys.stdin)
dists, urls, damaged = {}, {}, {}
for dist in md.distributions():
    if not dist.metadata["Name"]: continue
    name = canon(dist.metadata["Name"]); dists.setdefault(name, dist.version)
    direct = dist.read_text("direct_url.json")
    if direct: urls[re.sub(r"(\.git)?/?$", "", json.loads(direct)["url"]).lower()] = name
    lost = [str(f) for f in (dist.files or [])
            if not str(f).startswith("..") and "__pycache__" not in str(f)
            and not str(f).endswith((".pyc", ".pyi")) and ".dist-info" not in str(f)
            and not Path(dist.locate_file(f)).exists()]
    # Packages of one group share files, so repairing one would overwrite another.
    if lost: damaged[name] = {"version": dist.version, "count": len(lost), "direct": bool(direct)}
groups = [[canon(n) for n in g] for g in job["interchangeable"]]
skip = {canon(n) for n in job["skip"]}
for group in groups:
    if sum(n in dists for n in group) > 1:
        for n in group: damaged.pop(n, None)
def present(name): return next((n for g in groups if name in g for n in g if n in dists), name if name in dists else None)
missing, kept = {}, []
for line in job["requirements"]:
    line = re.sub(r"(^|\s)#(?!egg=).*$", "", line).strip()
    if not line or line.startswith("-"): continue
    if re.match(r"(git\+|https?://)", line):
        url = re.sub(r"[#;].*$", "", line).strip()
        plain = re.sub(r"(\.git)?/?$", "", re.sub(r"(?<=[^/])@[^/]*$", "", url.removeprefix("git+"))).lower()
        egg = re.search(r"#egg=([\w.-]+)", line)
        name = canon(egg.group(1)) if egg else canon(re.split(r"-\d", plain.rsplit("/", 1)[-1])[0])
        if name not in skip and plain not in urls and name not in dists: missing.setdefault(name, line)
        continue
    try: req = Requirement(line)
    except Exception: kept.append("unreadable requirement: " + line[:80]); continue
    if req.marker and not req.marker.evaluate({"extra": ""}): continue
    name = canon(req.name); found = present(name)
    if name in skip: continue
    if found is None: missing.setdefault(name, line)
    elif found == name and not req.specifier.contains(dists[name], prereleases=True):
        kept.append(f"{name} {dists[name]} (a node asks for {req.specifier})")
wrong = [l for l in job["hold"] if canon(Requirement(l).name) in dists
         and not Requirement(l).specifier.contains(dists[canon(Requirement(l).name)], prereleases=True)]
json.dump({"missing": missing, "kept": sorted(set(kept)), "damaged": damaged, "hold": wrong,
           "installed": {n: v for n, v in dists.items()}}, sys.stdout)
'''


class Environment:
    """One ComfyUI virtual environment (.venv, .venv-rocm, ...)."""

    def __init__(self, venv: Path, report: Report):
        self.venv, self.report = venv, report
        self.python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        self.backend = "rocm" if venv.name == ".venv-rocm" else "directml" if "directml" in venv.name else "cuda"

    def pip(self, *args: str, constraints: list[str] | None = None) -> subprocess.CompletedProcess:
        command = [str(self.python), "-m", "pip", "install", "--no-input", "--prefer-binary",
                   "--retries", "5", "--timeout", "120"]
        with tempfile.TemporaryDirectory(prefix="custom-wan-pip-") as folder:
            if constraints:
                path = Path(folder) / "constraints.txt"
                path.write_text("\n".join(constraints) + "\n", encoding="utf-8")
                command += ["-c", str(path)]
            return subprocess.run([*command, *args], capture_output=True, text=True,
                                  encoding="utf-8", errors="replace")

    def inspect(self, requirements: list[str], rules: dict) -> dict:
        job = {
            "requirements": requirements,
            "interchangeable": rules["interchangeable"],
            "skip": rules["skip"]["all"] + rules["skip"].get(self.backend, []),
            "hold": self.hold(rules),
        }
        result = subprocess.run([str(self.python), "-c", INSPECT], input=json.dumps(job),
                                capture_output=True, text=True, encoding="utf-8")
        if result.returncode != 0:
            raise RuntimeError(f"{self.venv.name}: could not read its packages: {result.stderr[-400:]}")
        return json.loads(result.stdout)

    def hold(self, rules: dict) -> list[str]:
        return rules["hold"]["all"] + rules["hold"].get(self.backend, [])

    def repair(self, damaged: dict) -> None:
        """Reinstall packages whose files are gone, at the same version."""
        if "pip" in damaged:
            # A damaged pip cannot repair itself; ensurepip carries its own copy.
            shutil.rmtree(self.venv / "Lib/site-packages/pip", ignore_errors=True) if os.name == "nt" else None
            for info in (self.venv / "Lib/site-packages").glob("pip-*.dist-info"):
                shutil.rmtree(info, ignore_errors=True)
            subprocess.run([str(self.python), "-m", "ensurepip", "--upgrade"], check=True, capture_output=True)
            self.pip("--upgrade", "pip")
            self.report.change(f"{self.venv.name}: reinstalled pip")
        for name, state in damaged.items():
            if name == "pip":
                continue
            # A build from a URL or with a local tag (+cu128) is not on PyPI.
            if state["direct"] or "+" in state["version"]:
                self.report.warn(f"{self.venv.name}: {name} {state['version']} lacks {state['count']} files; reinstall it by hand")
                continue
            result = self.pip("--force-reinstall", "--no-deps", f"{name}=={state['version']}")
            if result.returncode == 0:
                self.report.change(f"{self.venv.name}: repaired {name} ({state['count']} missing files)")
            else:
                self.report.warn(f"{self.venv.name}: could not repair {name}: {last_line(result)}")

    def install_core(self, comfyui: Path, rules: dict, installed: dict) -> None:
        """ComfyUI's own pins: backend libraries, interface, templates, manager."""
        files = [comfyui / n for n in ("requirements.txt", "manager_requirements.txt") if (comfyui / n).is_file()]
        torch = [f"{n}=={installed[n]}" for n in ("torch", "torchvision", "torchaudio", "torch-directml") if n in installed]
        arguments = [part for path in files for part in ("-r", str(path))]
        result = self.pip(*arguments, *self.hold(rules), constraints=torch + self.hold(rules))
        if result.returncode != 0:
            raise RuntimeError(f"{self.venv.name}: ComfyUI's requirements failed: {last_line(result)}")
        for line in result.stdout.splitlines():
            if line.startswith("Successfully installed"):
                self.report.change(f"{self.venv.name}: {line}")

    def install_missing(self, missing: dict, installed: dict, rules: dict) -> None:
        """Add packages without moving anything that is already installed."""
        frozen = [f"{n}=={v}" for n, v in installed.items()]
        alone = set(rules["install_without_dependencies"])
        together = [line for name, line in missing.items() if name not in alone]
        groups = [([], together)] if together else []
        if together and self.pip(*together, constraints=frozen).returncode != 0:
            groups = [([], [line]) for line in together]
        elif together:
            self.report.change(f"{self.venv.name}: installed {', '.join(sorted(set(missing) - alone))}")
            groups = []
        groups += [(["--no-deps"], [line]) for name, line in missing.items() if name in alone]
        for options, lines in groups:
            result = self.pip(*options, *lines, constraints=frozen)
            if result.returncode == 0:
                self.report.change(f"{self.venv.name}: installed {lines[0]}")
            else:
                self.report.warn(f"{self.venv.name}: skipped {lines[0]}: {last_line(result)}")


def last_line(result: subprocess.CompletedProcess) -> str:
    lines = [text for text in (result.stderr or result.stdout).splitlines() if text.startswith("ERROR")]
    return (lines or (result.stderr or "").strip().splitlines() or ["unknown error"])[-1][:300]


def node_requirements(comfyui: Path) -> list[str]:
    lines = []
    for path in sorted((comfyui / "custom_nodes").glob("*/requirements.txt")):
        if not path.parent.name.endswith(".disabled"):
            lines += path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    return lines


def update_environment(environment: Environment, comfyui: Path, rules: dict, report: Report,
                       before: list[str] | None = None) -> None:
    """Update one environment.

    `before` holds the node requirements from before this update. A package that
    was already absent then stays absent: the nodes load without it, and adding
    dozens of optional packages could break a working environment. None, for a
    new environment, installs everything.
    """
    undeclared = rules["undeclared"]["all"] + rules["undeclared"].get(environment.backend, [])
    # Requirements a node wrote down win over the bare names listed here.
    requirements = node_requirements(comfyui) + undeclared
    state = environment.inspect(before or [], rules)
    if not {"torch", "torch-directml"} & set(state["installed"]):
        print(f"[update] {environment.venv.name}: no PyTorch, so ComfyUI cannot run from it; skipped")
        return
    absent = set(state["missing"]) if before is not None else set()
    if state["damaged"]:
        environment.repair(state["damaged"])
    if environment.backend != "directml":  # wan2_cli.py pins comfy-kitchen there
        environment.install_core(comfyui, rules, state["installed"])
    state = environment.inspect(requirements, rules)
    wanted = set(environment.inspect(undeclared, rules)["missing"])
    missing = {n: line for n, line in state["missing"].items() if n in wanted or n not in absent}
    if missing:
        environment.install_missing(missing, state["installed"], rules)
    optional = sorted(set(state["missing"]) - set(missing))
    if optional:
        print(f"[update] {environment.venv.name}: absent before this update and left out: {', '.join(optional)}")
    for kept in state["kept"]:
        print(f"[update] {environment.venv.name}: kept {kept}")
    repair = ROOT / "patches" / "repair_custom_nodes.py"
    if os.name == "nt" and repair.is_file():
        result = subprocess.run([str(environment.python), str(repair), "--comfyui", str(comfyui),
                                 "--install-dependencies"], capture_output=True, text=True,
                                encoding="utf-8", errors="replace")
        print(result.stdout, end="")
        if result.returncode != 0:
            report.warn(f"{environment.venv.name}: node repairs failed: {result.stderr.strip()[-300:]}")


def environments(comfyui: Path) -> list[Path]:
    return [p for p in sorted(comfyui.glob(".venv*")) if (p / "pyvenv.cfg").is_file()]


def update_all(comfyui: Path, manifest: dict, report: Report, *, nodes: bool = True, pinned: bool = False,
               with_manager: bool = False, new_venv: str | None = None) -> None:
    """Nodes, then their weights, then every environment of this checkout.

    `new_venv` names an environment that was just created and needs everything.
    """
    before = node_requirements(comfyui)
    if nodes:
        update_nodes(comfyui, manifest, report, pinned=pinned, with_manager=with_manager)
        assets = json.loads((ROOT / "config" / "node-assets.json").read_text(encoding="utf-8"))
        download_assets(comfyui, assets, report)
    rules = json.loads((ROOT / "config" / "node-packages.json").read_text(encoding="utf-8"))
    for venv in environments(comfyui):
        try:
            update_environment(Environment(venv, report), comfyui, rules, report,
                               None if venv.name == new_venv else before)
        except Exception as error:
            report.warn(str(error))


def save_report(comfyui: Path, report: Report) -> Path:
    path = comfyui / "user" / "custom-wan-update.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{datetime.now():%Y-%m-%d %H:%M}", *report.changed, *(f"ATTENTION: {t}" for t in report.attention)]
    previous = path.read_text(encoding="utf-8") if path.is_file() else ""
    # Old revisions are listed here, so a node can be taken back by hand.
    path.write_text(("\n".join(lines) + "\n\n" + previous)[:200_000], encoding="utf-8")
    return path


# ------------------------------ running servers -------------------------------


def running_servers(comfyui: Path) -> list[str]:
    """Programs using this checkout or its environments; they lock its files.

    That includes other projects' Python programs run from one of the .venv*
    folders: pip cannot replace a library that one of them has loaded.
    """
    if os.name == "nt":
        command = ("Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | "
                   "ForEach-Object { \"$($_.ProcessId)|$($_.ExecutablePath)|$($_.CommandLine)\" }")
        output = subprocess.run(["powershell", "-NoProfile", "-Command", command], check=True,
                                capture_output=True, text=True, errors="replace").stdout
        rows = [line.split("|", 2) for line in output.splitlines() if line.count("|") >= 2]
    else:
        output = subprocess.run(["ps", "-eo", "pid=,args="], check=True, capture_output=True, text=True).stdout
        rows = [[pid, "", args] for pid, _, args in (line.strip().partition(" ") for line in output.splitlines())]
    return match_servers(rows, comfyui)


def match_servers(rows: list[list[str]], comfyui: Path) -> list[str]:
    prefix = str(comfyui.resolve()).replace("\\", "/").lower() + "/"
    own = {str(os.getpid()), str(os.getppid())}
    found = []
    for pid, executable, line in rows:
        text = f"{executable} {line}".replace("\\", "/").lower()
        if "/.vscode" in text:  # editor language servers load no packages from here
            continue
        script = re.search(r"([\w.-]+\.py)\b", line)
        if pid not in own and (f"{prefix}.venv" in text or f"{prefix}main.py" in text):
            found.append(f"{pid} {script.group(1) if script else 'python'}")
    return found
