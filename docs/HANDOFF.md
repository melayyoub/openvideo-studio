# Handoff log

Newest first. Update after every significant step.

## 2026-12-25 — Every install and `npm run update` take the latest ComfyUI and nodes

Done
- New `scripts/node_updates.py`, used by `install.ps1`, `install.sh`, `wan2_installer.py install` and the new `wan2_installer.py update` (`npm run update`). Order: ComfyUI, all custom nodes (Git and registry), node weights, then every `.venv*` that has PyTorch. Rules are in README "Updating", `config/node-packages.json` and `config/node-assets.json`.
- `config/nodes.json`: added ComfyUI-SAM2. `revision` is now the last reviewed commit, used only with `-PinnedNodes`.
- `patches/sam2_transformers5.py`: SAM2's text encoder works with transformers 4 and 5. Applied. SAM2 passed live on both workers (AMD 8189, NVIDIA 8190).
- `scripts/clean-project.ps1` keeps the weights listed in `config/node-assets.json`; it still deletes other model files older than 30 days.
- ComfyUI-Impact-Pack: `.git` was damaged, rebuilt at the same commit (429d0159). The old one is in `ComfyUI/user/custom-wan-replaced/`.
- Rehearsed on copies: 15 outdated nodes update without clashes; a second run changes nothing.
- `scripts/Installer.Venv.psm1`: on Windows PowerShell 5.1 a harmless taskkill message no longer aborts the install (2026-12-27).

Next
- The real update has not run: it needs the gateway and apexKids' TTS worker (it runs from `.venv`) stopped. Then `npm run update`, `npm run wstart`, and check that all nodes import on both workers.
- `.venv-rocm` still has kornia 0.9.2 (LTXVideo needs 0.8.2) and older interface packages; the update fixes both.
- `npm run check` stops at Ruff because of older errors in `reallexi_handoff/` and `Reallexi_Music_Video_Studio_Installer/`.

## 2026-12-16 — ComfyUI ports moved off the gateway's 8188

Done
- `npm run wstart` now starts the MultiAIUI gateway (8188 with the AMD and NVIDIA workers and AI service detection) through `scripts/start-gateway.ps1`, which finds MultiComfyUI next to this project or in `MULTIAIUI_HOME` and passes arguments on (`npm run wstart -- --restart`). Without MultiAIUI it starts one ComfyUI as before. The old single-ComfyUI auto-detect is `npm run wstart:comfy`; `wstart:cuda`/`wstart:amd` still start one ComfyUI on 8190/8189 and conflict with the gateway's workers.
- `wan2_cli.py` never starts ComfyUI on 8188, which now belongs to the MultiAIUI gateway (MultiComfyUI repo). With no `--port`, it picks 8189 for AMD/ROCm, 8190 for NVIDIA/CUDA, and 8191 for DirectML/CPU, so `npm run wstart:amd` and `npm run wstart:cuda` run side by side.
- The installers (`install.ps1`, `install.sh`, `wan2_installer.py`) now default to 8190 (CUDA) and reject 8188.
- The "stop the old server" step skips the gateway's own workers (`worker_entry.py`). Before this, starting on 8189 or 8190 would have hard-killed the gateway's AMD or CUDA worker in the middle of a render. When the port is taken, startup now stops with a clear message.
- README, docs/windows-installer.md and site/index.html are updated. Tests: `tests/test_port_validation.py` 44 passing.

Open
- `reallexi_handoff/config.json` points at `http://127.0.0.1:8188`, the MultiAIUI gateway, which tracks and queues the calls. It sends no extra header and needs none once the gateway runs the keyless-API build.
- While the gateway runs with managed workers, 8189 and 8190 are taken. Use the gateway, or stop it before starting a standalone ComfyUI.
- Pages workflow: upgraded to checkout v7, configure-pages v6, upload-pages-artifact v5 and deploy-pages v5. The v3/v4 pair failed with "No artifacts named github-pages".
