# Architecture

This repository is a local bootstrap and launch layer around third-party
ComfyUI and Wan assets. It does not operate an application backend, account
system, media store, telemetry service, or hosted inference API.

## Component view

```mermaid
flowchart LR
    U[User] --> W[Windows install.ps1]
    U --> B[Unix install.sh]
    B --> P[wan2_installer.py]
    W --> C[Local ComfyUI checkout]
    P --> C
    W --> V[ComfyUI/.venv]
    P --> V
    W --> M[ComfyUI/models]
    P --> M
    L[wan2_cli.py launcher] --> C
    L --> V
    C --> O[Local prompts and outputs]
    G[Git and package hosts] --> C
    G --> V
    H[Hugging Face model repository] --> M
```

Text alternative: the user selects the Windows installer or the Unix wrapper.
The Unix wrapper delegates to the Python installer. Both prepare a local
ComfyUI checkout, isolated virtual environment, and model directories. The
launcher starts that local checkout. Source, packages, and models enter from
third-party network services; prompts and outputs remain in the local ComfyUI
deployment unless an installed component sends them elsewhere.

## Installation flow

```mermaid
sequenceDiagram
    actor User
    participant Installer
    participant Git as Git host
    participant Packages as Package indexes
    participant Models as Model host
    participant Local as Local ComfyUI tree

    User->>Installer: choose platform, backend, model set, and options
    Installer->>Installer: validate arguments and paths
    Installer->>Git: clone or update ComfyUI
    Installer->>Local: create or reuse .venv
    Installer->>Packages: install PyTorch and requirements
    Installer->>Models: download selected model files
    Installer->>Local: verify interpreter and dependencies
    User->>Local: start ComfyUI on loopback by default
```

Both installers query ComfyUI's stable `vMAJOR.MINOR.PATCH` tags at setup time,
select the highest version, fetch that tag, and verify its commit before
updating or cloning. Each installation therefore records a release tag rather
than following an unpinned development branch. Curated custom nodes remain
pinned separately in `config/nodes.json` to protect workflow compatibility.

The Windows path performs a virtual-environment lock preflight before its
destructive recreation step. Its default is to fail and report scoped blockers;
process termination requires explicit selection. Deletion is constrained by
the checks in `scripts/Installer.Venv.psm1`.

The Unix shell wrapper validates and normalizes arguments before delegating to
`wan2_installer.py`. Its dry-run mode prints command construction without cloning,
installing, or downloading.

## Filesystem ownership

The project-authored installers and launchers live at the repository root.
Runtime state is placed beneath `ComfyUI/`: upstream source, `.venv`, any
launcher-provisioned per-backend venvs (`.venv-cuda`, `.venv-rocm`,
`.venv-directml`),
custom nodes, models, and outputs. That tree is excluded from the parent
repository's version control. Example workflow JSON is stored in `examples/`; operational
guidance and architecture decisions belong in `docs/`.

## Trust boundaries

- Git hosts, Python package indexes, the PyTorch package index, Hugging Face,
  and optional custom-node sources are external supply-chain boundaries.
- The curated custom-node stack installs from immutable commits pinned in
  `config/nodes.json`. Changing a pin, adding a node, or adding a new upstream
  is a review-sensitive supply-chain change.
- The current installer follows upstream branches or repository paths in
  several places. A successful TLS download is not the same as an immutable,
  checksum-verified artifact.
- The launcher self-provisions per-backend environments: requesting a device
  the current environment does not provide creates a sibling venv
  (`ComfyUI/.venv-directml`, `ComfyUI/.venv-rocm`, or `ComfyUI/.venv-cuda`)
  and installs the torch stack, ComfyUI requirements, and custom-node
  requirements from the package indexes at launch time. This is a
  package-index supply-chain event outside the installer flow.
- The ROCm backend adds `rocm.nightlies.amd.com` as an index. It serves AMD's
  per-architecture nightly builds, not release artifacts, so it is a weaker
  supply-chain guarantee than the pinned PyTorch index the other backends use.
  `OVS_ROCM_INDEX` redirects it.
- `HF_TOKEN`, when present, is a user-provided credential used for model-host
  access. It must never be committed or pasted into an Issue.
- Loopback binding limits ordinary remote access; it is not authentication.
  `--listen-all` intentionally crosses the host network boundary.
- ComfyUI and custom nodes execute code with the permissions of the launching
  user. Review third-party code before installing it.

## Change boundaries

Keep platform wrappers, installation orchestration, model manifests, venv
process/deletion controls, and launch argument construction independently
testable. New hosted services, analytics, authentication, or remote execution
would change the current local-only product boundary and require an explicit
architecture and privacy review.
