---
name: tela
version: 0.5.18
description: Run bare-metal multi-model video, audio, and high-resolution image generation with sfumato-ai/tela. Pick a model under models/ and tasks/<model>/, or an engine-wide playbook in tasks/ (low-vram-ram, serve, quantize).
---

# `tela` — Bare-Metal Multi-Model Inference Engine

Zero-Python C++20/CUDA inference engine ([`sfumato-ai/tela`](https://github.com/sfumato-ai/tela)) for local video, audio, and high-resolution still generation.
Runs on NVIDIA RTX 30 / 40 / 50 series GPUs — Ampere (`sm_86`), Ada (`sm_89`), and Blackwell (`sm_120`, `sm_121` DGX Spark) on Linux and Windows (`3–96 GB` VRAM, CUDA 12.8+, `ffmpeg` + `ffprobe`).

Always read **both** your model's prompting guide (`models/<model>.md`) and its task playbook (`tasks/<model>/<task>.md`) before composing a command or prompt.

## Supported models

| Model family | Prompting & model guide | Tasks folder |
|---|---|---|
| **MiniMax-H3** | [`models/minimax-h3.md`](models/minimax-h3.md) | [`tasks/minimax-h3/`](tasks/minimax-h3/) (`t2i`, `i2i`, `t2v`, `i2v`, `ref2v`, `v2v-edit`, `long-video`, `refmod`) |

## Engine-wide tasks

| Task | When to use | Playbook |
|---|---|---|
| `low-vram-ram` | Fit inside 3–16 GB VRAM or 8–16 GiB RAM (`--vram-budget`, `--ram-budget`, `--spill-dir`), sparse attention & step caching | [`tasks/low-vram-ram.md`](tasks/low-vram-ram.md) |
| `serve` | Persistent OpenAI-compatible HTTP server (`tela serve` `/v1/*`) & ComfyUI thin nodes | [`tasks/serve.md`](tasks/serve.md) |
| `quantize` | Export INT4/W4A8 or Blackwell NVFP4 checkpoints (`tela quantize`), capture & apply Full-Hessian calibration | [`tasks/quantize.md`](tasks/quantize.md) |

## Quick CLI overview

Five subcommands:

- `tela render [flags]` — generate a still, video, batch (`--guides list.txt`), or storyboard (`--shots @board.json`).
- `tela refmod --ref <path>[:size] ... -o <name|path>` — pre-encode references into reusable `.safetensors` latents.
- `tela serve [--listen 127.0.0.1:8765] [render-defaults]` — persistent HTTP/JSON server keeping weights and caches warm.
- `tela doctor [--json] [--device N] [--models dir]` — verify GPU arch, VRAM, host RAM, model roots, cache, and `ffmpeg`/`ffprobe`.
- `tela quantize --in <ckpt> -o <out.safetensors> [--format int4|nvfp4] [flags]` — export quantized checkpoints.

Universal `tela render` flags:

| Flag | What it does |
|---|---|
| `--checkpoint <file>` / `--preset <name>` | Select a diffusion checkpoint or named preset |
| `--lora <file[:strength[:fold\|branch\|ref]]\|none>` | Load LoRA (repeatable); `:fold` on INT8/BF16, `:branch` on INT4/NVFP4, `:ref` for reference-row adapters |
| `--ref <path[:size][:w<spec>]>` | Repeatable image, video, or audio reference |
| `--prompt <text\|@file>` | Prompt text or `@/abs/prompt.txt` (CLI only; HTTP endpoints take literal strings) |
| `--size <WxH\|Xmp>` / `--frames <N>` | Output resolution (multiples of 32) and frame count (`1` for stills) |
| `--audio <forced\|generate\|none\|path>` | Reuse guide audio (`forced`), synthesize audio (`generate`), mute (`none`), or attach an audio file |
| `--sampler <name>` / `--steps <N>` / `--knots <csv>` / `--shift <V/A>` | Flow-matching solver, step count or explicit sigma ladder (mutually exclusive), and shift |
| `--quant <part>=<type>` | Repeatable precision override (`dit=...`, `text=...`, `attn=...`, `vae-video-dec=...`) |
| `--spark <on\|off>` | Block-sparse top-k attention for long videos and high-res stills |
| `--upscaler <spec>` | Universal chained SR post-pass (`<name\|path\|off>[:x1\|:x2\|:x2.25\|:x4][:creativity=0..8][:tile=px][:overlap=0..0.49]`); deloads base generator before upscaling |
| `-o <path>` / `--name <tmpl>` / `--seed <N\|-1>` | Output file or folder (auto-created; omit `-o` for `~/tela-output/`); `--seed` defaults to `0` (`-1` or `random` picks a random 32-bit seed) |

## Model roots (zero symlinks)

`tela` never auto-downloads weights. Bare filenames resolve in order:

1. `--models <dir>` — strict single-root override (disables fallback).
2. `$TELA_MODELS` (default `~/.tela/models`) — primary root and the only write target (`tela refmod` writes to `refmods/`).
3. `$COMFYUI_MODELS` (auto-discovers `~/ComfyUI/models`, or `%USERPROFILE%\Documents\ComfyUI\models` on Windows) — read-only fallback (`COMFYUI_MODELS=off` disables).
4. Explicit paths (`/abs/...`, `./...`) load directly with zero search.

Expected subfolders under a root: `diffusion_models/`, `text_encoders/`, `vae/`, `loras/`, `refmods/`.

## Universal golden rules

1. **Read both the model guide and the task playbook.** `models/` holds prompting syntax, checkpoints, presets, and schedules; `tasks/` holds CLI workflows and engine guards.
2. **Keep the live terminal HUD on.** Never pass `--preview off`; leave `--preview auto` (default) or `--preview on`.
3. **Run `tela doctor` first on an unfamiliar machine.** Verify GPU architecture, VRAM/RAM, installed models, and `ffmpeg`/`ffprobe` before rendering.
4. **Match LoRA mode to checkpoint precision.** `:fold` (default, `0 ms` overhead) requires INT8 or BF16 weights. Pre-quantized INT4 and NVFP4 checkpoints require `:branch`. `:ref` runs a runtime reference-row branch (works on INT8, INT4, and NVFP4). Default `--cfg` is `1.0` and default `--seed` is `0` (`--seed -1` for random).
5. **Respect geometry and non-overwrite behavior.** Explicit `WxH` must be positive multiples of 32. Image extensions (`.png`, `.jpg`, `.jpeg`, `.webp`) auto-set `--frames 1` and disable audio. Existing `-o` files auto-bump (`name_00001.ext`) unless `TELA_OVERWRITE=1`.
6. **Never pass `--steps` and `--knots` together.** They are mutually exclusive and last flag wins.

## Quick install, `tela doctor` & environment variables

```bash
# Linux x86_64 (Windows PowerShell: irm https://raw.githubusercontent.com/sfumato-ai/tela/main/install.ps1 | iex)
curl -fsSL https://raw.githubusercontent.com/sfumato-ai/tela/main/install.sh | sh
tela --version && tela doctor --json
```

Environment variables (CLI flags always override env):

- `TELA_MODELS` (`~/.tela/models`), `COMFYUI_MODELS` (`~/ComfyUI/models`, `off` disables), `TELA_CACHE` (`~/.cache/h3`)
- `TELA_OUTPUT_DIR` (`~/tela-output`), `TELA_OUTPUT_NAME` (`%date:yyyy-MM-dd%_%counter%_%guide%_%prompt%_s%seed%`), `TELA_OVERWRITE` (`0`)
- `TELA_CRF` (`16`, `libx264` `0..51`), `TELA_VRAM_BUDGET` (`auto`), `TELA_RAM_BUDGET` (`auto`), `TELA_SPILL_DIR`, `TELA_GPU_LIMIT` (`100`), `TELA_PRELOAD_CODECS` (`off`), `TELA_PREVIEW_PROTO` (`auto`), `NO_COLOR`
