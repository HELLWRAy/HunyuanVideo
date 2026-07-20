# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

HunyuanVideo is Tencent's open-source 13B-parameter text-to-video diffusion model. This repository contains **inference-only** code (no training): PyTorch model definitions, sampling pipeline, and a Gradio demo. Weights are downloaded separately into `ckpts/` (see `ckpts/README.md`).

Running the model requires an NVIDIA GPU with 45–60GB+ memory and the downloaded checkpoints. In an environment without these, changes can only be verified by code review and import checks — not by running inference.

## Commands

### Setup

```bash
# Python 3.10.9, PyTorch 2.4.0 (CUDA 11.8 or 12.4)
python -m pip install -r requirements.txt
# Optional but recommended: flash attention v2
python -m pip install ninja
python -m pip install git+https://github.com/Dao-AILab/flash-attention.git@v2.6.3
# Optional: xDiT for multi-GPU parallel inference
python -m pip install xfuser==0.4.0
```

Checkpoints: `huggingface-cli download tencent/HunyuanVideo --local-dir ./ckpts`, plus the two text encoders (llava-llama-3-8b processed via `hyvideo/utils/preprocess_text_encoder_tokenizer_utils.py` into `ckpts/text_encoder`, and openai/clip-vit-large-patch14 into `ckpts/text_encoder_2`). Full instructions in `ckpts/README.md`. The checkpoint root can be overridden with the `MODEL_BASE` env var (see `hyvideo/constants.py`).

### Inference

```bash
# Single GPU (see scripts/run_sample_video.sh)
python3 sample_video.py \
    --video-size 720 1280 --video-length 129 --infer-steps 50 \
    --prompt "A cat walks on the grass, realistic style." \
    --flow-reverse --use-cpu-offload --save-path ./results

# Gradio web demo (port 8081; SERVER_NAME/SERVER_PORT env vars to override)
python3 gradio_server.py --flow-reverse

# Multi-GPU sequence-parallel via xDiT (see scripts/run_sample_video_multigpu.sh)
torchrun --nproc_per_node=8 sample_video.py \
    --video-size 1280 720 --video-length 129 --infer-steps 50 \
    --prompt "..." --flow-reverse \
    --ulysses-degree 8 --ring-degree 1 --save-path ./results
```

### Tests

There is no pytest/CI/lint infrastructure. The only test is a distributed attention-parity script that requires GPUs and xfuser:

```bash
torchrun --nproc_per_node=<N> tests/test_attention.py
```

It compares single-GPU `attention()` output against xfuser's `xFuserLongContextAttention` for the double-stream and single-stream block shapes.

## Architecture

Generation pipeline: text prompt → dual text encoders → flow-matching denoising in a spatio-temporally compressed latent space by a diffusion transformer (DiT) → causal 3D VAE decode → video frames.

### Flow of control

1. `sample_video.py` / `gradio_server.py` — entry points. Parse args, build a `HunyuanVideoSampler`, call `.predict()`, save MP4 with `save_videos_grid` (24 fps).
2. `hyvideo/config.py` — the single registry of all CLI arguments (network, VAE/text-encoder, denoise schedule, inference, parallelism). New options belong here; `sanity_check_args` validates VAE/latent channel consistency.
3. `hyvideo/inference.py` — the assembly point:
   - `Inference.from_pretrained()` builds the transformer (`load_model`), loads DiT weights (`--dit-weight`, keyed by `--load-key` module/ema), the VAE (`load_vae`), and both `TextEncoder`s. It also initializes torch.distributed + xfuser model parallelism when `--ulysses-degree`/`--ring-degree` > 1.
   - `HunyuanVideoSampler` (subclass) creates the `HunyuanVideoPipeline` and `FlowMatchDiscreteScheduler`, computes 3D RoPE frequencies per resolution (`get_rotary_pos_embed`), and implements `predict()`.
   - `parallelize_transformer()` monkey-patches `transformer.forward` to shard the latent along H or W across sequence-parallel ranks and all-gather the output; it injects `xFuserLongContextAttention` into every block.
4. `hyvideo/diffusion/pipelines/pipeline_hunyuan_video.py` — diffusers-style `HunyuanVideoPipeline` (denoising loop, CFG, VAE decode). `hyvideo/diffusion/schedulers/scheduling_flow_match_discrete.py` — flow-matching Euler scheduler (`--flow-shift`, `--flow-reverse`).

### Core model components

- `hyvideo/modules/models.py` — `HYVideoDiffusionTransformer`: the "dual-stream to single-stream" design. `MMDoubleStreamBlock`s (20) process video and text tokens separately; `MMSingleStreamBlock`s (40) process the concatenated sequence. Model variants live in the `HUNYUAN_VIDEO_CONFIG` dict (default `HYVideo-T/2-cfgdistill`, which uses embedded/distilled guidance — `--embedded-cfg-scale`, with `--cfg-scale` at 1.0).
- `hyvideo/modules/attenion.py` (filename typo is historical — do not rename, it is imported everywhere) — unified `attention()` supporting `flash`/`torch`/`vanilla` modes via `MEMORY_LAYOUT`; flash-attn is optional at import time.
- `hyvideo/modules/posemb_layers.py` — N-d rotary position embeddings (`rope_dim_list` [16, 56, 56] for T/H/W).
- `hyvideo/modules/token_refiner.py` — bidirectional refiner applied to MLLM text features (torch attention mode only).
- `hyvideo/vae/` — `AutoencoderKLCausal3D` with CausalConv3D blocks. The default `884-16c-hy` name encodes compression: 4x time, 8x8 space, 16 latent channels. Tiling is on by default (`--vae-tiling`) to bound memory.
- `hyvideo/text_encoder/__init__.py` — `TextEncoder` wraps both encoders: primary "llm" (llava-llama-3-8b MLLM, hidden states from `--hidden-state-skip-layer`, 256-token limit) and secondary "clipL" (CLIP-L pooled embedding, 77 tokens).
- `hyvideo/constants.py` — precision maps, checkpoint-path registries (`VAE_PATH`, `TEXT_ENCODER_PATH`, `TOKENIZER_PATH` keyed by short names used in CLI choices), the default negative prompt, and the MLLM prompt templates. Templates carry a `crop_start` token offset used to strip the system/instruction prefix from encoder hidden states — if you edit a template, its `crop_start` must be recomputed.
- `hyvideo/prompt_rewrite.py` — Normal/Master mode prompts for the (separately deployed) Hunyuan-Large prompt-rewrite model; not invoked by this codebase.

## Conventions and constraints

- Video length must be **4n+1** frames (3D VAE temporal compression), e.g. 129; height/width are aligned to 16 pixels in `predict()`. Supported resolution/aspect combinations are tabled in `README.md`.
- Default dtypes: DiT bf16, VAE and text encoders fp16 (`PRECISION_TO_TYPE` in constants).
- `--use-cpu-offload` is required for 720p on a single 80GB GPU and is **incompatible with multi-GPU parallelism**.
- Multi-GPU: world size must equal `ulysses_degree × ring_degree`, and the latent H/2 or W/2 must divide evenly by it (valid combinations are tabled in `scripts/run_sample_video_multigpu.sh`). xfuser imports are wrapped in try/except so single-GPU use works without it — keep that pattern.
- Only rank 0 (`LOCAL_RANK`) saves outputs in distributed runs.
- `README_zh.md` mirrors `README.md` in Chinese — update both for user-facing doc changes.
