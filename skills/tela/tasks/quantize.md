# Task: Checkpoint Quantization & Full-Hessian Calibration (`tela quantize`)

**When to use:** Export a self-contained universal INT4 (`w4a8`, runs on `sm_86`/`sm_89`/`sm_120`/`sm_121`) or Blackwell NVFP4 (`sm_120`/`sm_121`) checkpoint from an INT8/BF16 DiT (optionally folding a LoRA at `0 ms` runtime cost), quantize a text encoder, or capture empirical Hessians for Full-Hessian GPTQ calibration.

## Pick your mode

| Mode | Speed | When to Use |
|---|---|---|
| **Zero-dataset fast `tela quantize`** | ~30 s on RTX 4090 | Fast custom DiT + folded LoRA bake using bundled activation scales |
| **Full-Hessian GPTQ (`--capture-hessians` → `--hessians`)** | Minutes (multi-run capture + Cholesky GPTQ) | Highest production quantization quality (both INT4 and Blackwell NVFP4) |
| **Text encoder quantization** | Fast one-shot | Shrink INT8/BF16 text encoders to universal INT4 W4A8 (`--format int4`) or Blackwell NVFP4 (`--format nvfp4`) |

## Exact CLI recipes

### 1. Fast zero-dataset DiT quantization + folded LoRA

`--format` defaults to `int4` (universal W4A8); pass `--format nvfp4` for Blackwell NVFP4. Folded LoRAs bake into the exported weights with **0 ms runtime overhead** (no `:branch` needed at inference).

```bash
# Universal INT4 (W4A8) DiT with folded LoRA
tela quantize \
  --format int4 \
  --in <base_int8.safetensors> \
  --lora <adapter_bf16.safetensors>:1.0 \
  -o "$TELA_MODELS/diffusion_models/custom-int4.safetensors"

# Blackwell NVFP4 DiT with folded LoRA
tela quantize \
  --format nvfp4 \
  --in <base_int8.safetensors> \
  --lora <adapter_bf16.safetensors>:1.0 \
  -o "$TELA_MODELS/diffusion_models/custom-nvfp4.safetensors"
```

### 1b. NVFP4 with the pi-H3 DWD adapter baked in

`--dwd-adapter` on an NVFP4 export applies the adapter's DiT overlay and LoRA deltas before quantizing, and records `tela.baked_dwd_adapter` (file name, size, content hash) in the safetensors metadata. The pi-H3 F1 audio reference (blocks 46..49 MLP and the audio head from the unmodified base, or from `--pih3-f1-audio <donor>`) is baked as bf16 `tela_f1_ref.*` tensors (about 1.9 GB). Render with the same adapter: the DiT overlay and fold are skipped and only the DWD head is loaded from the adapter. A different adapter, or `--dwd-adapter` on an NVFP4 file with no baked DWD, is refused. `--pih3-split-b46-lora` is skipped on baked files. Use `--quant attn=fp8` (fp4 attention produces seams through the DWD head).

```bash
tela quantize --format nvfp4 --in <base_int8.safetensors> --dwd-adapter <pi_h3_adapter.safetensors> \
  --act-scales <h3-act-scales.safetensors> -o "$TELA_MODELS/diffusion_models/<name>_dwd_nvfp4.safetensors"
tela render --checkpoint <name>_dwd_nvfp4.safetensors --quant dit=nvfp4 --quant attn=fp8 \
  --dwd-adapter <pi_h3_adapter.safetensors> --pih3-f1-audio on ...
```

### 1c. NVFP4 rows bake for the speech fix (`--dwd-adapter-rows video`)

The folded bake in 1b cannot do `--dwd-adapter-rows video[:<a-b>]` (the speech fix) because the adapter LoRA is already inside every block. Add `--dwd-adapter-rows video` to the quantize command to get a rows bake instead: the overlay (adaln, blocks 46-49, `final_layer.*`) is applied, the LoRA is NOT folded (blocks 0-45 are base NVFP4), and the pieces the row split needs from the base are baked next to the F1 reference: base `final_layer.norm.weight`, base adaln weight and bias for all 50 blocks, and base blocks 46-49 `out_proj` as bf16, all under `tela_rows_base.*`, with `tela.baked_dwd_rows = 1` in the metadata (about 1.5 GB more than 1b). The block range is chosen at render time, not at bake time. The base checkpoint must have an audio stream.

```bash
tela quantize --format nvfp4 --in <base_int8.safetensors> --dwd-adapter <pi_h3_adapter.safetensors> \
  --dwd-adapter-rows video --act-scales <h3-act-scales.safetensors> \
  -o "$TELA_MODELS/diffusion_models/<name>_dwd_rows_nvfp4.safetensors"
tela render --checkpoint <name>_dwd_rows_nvfp4.safetensors --quant dit=nvfp4 --quant attn=fp8 \
  --dwd-adapter <pi_h3_adapter.safetensors> --dwd-adapter-rows video:12-24 --pih3-f1-audio on ...
```

The adapter is hash-checked as in 1b. A rows bake rendered without `--dwd-adapter-rows` (or without `--dwd-adapter`) is refused because its blocks are unfolded; an ordinary folded bake rendered with `--dwd-adapter-rows` is refused. `/status` advertises `capabilities.nvfp4_dwd_rows`.

### 2. Quantize a text encoder (explicit `--in` path required)

`tela quantize` auto-detects text encoder checkpoints when given their full path and exports W4A8 (`--format int4`) or Blackwell NVFP4 (`--format nvfp4`).

```bash
# Universal INT4 W4A8 text encoder
tela quantize \
  --format int4 \
  --in "$TELA_MODELS/text_encoders/<text_encoder_int8.safetensors>" \
  -o "$TELA_MODELS/text_encoders/<text_encoder_int4.safetensors>"

# Blackwell NVFP4 text encoder
tela quantize \
  --format nvfp4 \
  --in "$TELA_MODELS/text_encoders/<text_encoder_int8.safetensors>" \
  -o "$TELA_MODELS/text_encoders/<text_encoder_nvfp4.safetensors>"
```

### 3. Capture empirical Hessians & run Full-Hessian GPTQ

**Step A** — Run **2–4 representative `tela render` jobs** pointing at the same `--capture-hessians <dir>` (uses `< 1 GB` extra VRAM and accumulates per-block statistics across runs into `<dir>/block_*.bin` + `manifest.json`). No special capture flag is needed even if you plan to use `--hadamard 16` in Step B:

```bash
tela render \
  --checkpoint <base_int8.safetensors> \
  --quant dit=int8 --quant text=int8 --spark on \
  --lora <adapter_bf16.safetensors>:1.0 \
  --capture-hessians /tmp/tela_hessians \
  --prompt @/abs/calib_prompt.txt -o /tmp/calib_run1.mp4
```

**Step B** — Quantize using `--hessians /tmp/tela_hessians` (GPU FP64 Cholesky + Group-ActOrder GPTQ for INT4, or Full-Hessian Schur-Replay GPTQ + rank-32 SVDQuant for NVFP4):

```bash
tela quantize \
  --format nvfp4 \
  --in <base_int8.safetensors> \
  --lora <adapter_bf16.safetensors>:1.0 \
  --hessians /tmp/tela_hessians \
  -o "$TELA_MODELS/diffusion_models/custom-hessian-nvfp4.safetensors"
```

## Concrete examples

- **NVFP4 export with Hadamard-16 rotation and custom activation scales (`--act-scales`):**
  ```bash
  tela quantize \
    --format nvfp4 --hadamard 16 \
    --in <base_int8.safetensors> \
    --act-scales /abs/custom_act_scales.safetensors \
    -o "$TELA_MODELS/diffusion_models/custom-had16-nvfp4.safetensors"
  ```
- **Quantize from an isolated model root on GPU 1 (`--models`, `--device`):**
  ```bash
  tela quantize \
    --models /abs/models --device 1 --format int4 \
    --in <base_int8.safetensors> \
    --hessians /tmp/tela_hessians \
    -o /abs/models/diffusion_models/custom-int4.safetensors
  ```

## Gotchas & hard limits

- **`--format nvfp4` export runs on ANY supported NVIDIA GPU (`sm_86`/`sm_89`/`sm_120`/`sm_121`).** Blackwell is only required at *inference time*, not during quantization.
- **Custom output filenames auto-detect cleanly.** `tela` identifies quantization format and modality from safetensors tensor keys and metadata, never from filename substrings.
- **Text encoder quantization MUST pass an explicit `--in` path.** Bare filenames passed to `--in` search `diffusion_models/` only.
- **Streaming & VRAM:** `tela quantize` accepts `--models <dir>`, `--device <N>`, and `--vram-budget <spec>`. Both DiT and large text encoders stream layer-by-layer cleanly on 8–24 GB GPUs.
- **Activation scales with `--hessians`:** For DiT `--hessians <dir>`, bundled activation scales (or explicit `--act-scales`) still apply SmoothQuant/AWQ pre-scaling alongside Full-Hessian GPTQ. For text encoders, `--format int4` accepts optional `--act-scales`/`--hessians` (or runs data-free W4A8 when omitted), while `--format nvfp4` uses built-in 4/6 scale search plus optional `--hadamard 16`.
- **Always use a fresh `--capture-hessians <dir>` when switching checkpoints or LoRAs.** Capture accumulates into an existing directory; stale directories mix unrelated Hessians. Delete the capture folder (`rm -rf /tmp/tela_hessians`) once quantize finishes — Hessian `.bin` files can reach tens of gigabytes.
- **Upfront rejections:** `:branch` on `--lora` in `tela quantize` is rejected (quantize folds only); `--lora` on a text encoder is rejected; `--hadamard` accepts `none`/`off`/`0` or `16`/`on`/`1`.
