# Handoff log

Newest first. Update after every significant step.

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
