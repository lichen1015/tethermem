# TetherMem

TetherMem is an inference-time memory-routing modification for
[LongLive-RAG](https://github.com/qixinhu11/LongLive-RAG). It uses a per-frame
subject mask to route retrieved historical keys differently for subject and
background queries. This repository is a clean, standalone release assembled
from the final local TetherMem-v2 implementation and the modified LongLive-RAG
source tree that it actually ran against.

The default model is `Wan-AI/Wan2.1-T2V-1.3B`. The default generator and
retrieval encoder are `causal_forcing.pt` and `ae_latent_mem.pt` from
`qixinhu11/LongLive-RAG`. TetherMem does not use a LoRA adapter.

## What TetherMem changes

LongLive-RAG retrieves historical latent frames and concatenates their keys and
values between the attention sink and local causal window. The final
TetherMem-v2 `H` variant changes only retrieved-memory self-attention:

1. It adds `log(weight)` to attention logits instead of scaling values after
   softmax.
2. It splits subject and background queries into two SDPA calls, avoiding a
   dense query-by-key mask.
3. It labels each retrieved key frame with that frame's subject mask rather
   than tiling the current query mask over all history.
4. For background queries, it decays old background-memory keys while retaining
   a configurable floor.

Variant `A` is the matched full-memory LongLive-RAG baseline. Variant `B` is the
earlier TetherMem-v1 value-scaling path. Variants `D`, `G`, and `H` correspond
to logit routing, per-frame key masks, and final background age decay.

TetherMem-v2 is inference-only. There is no TetherMem-specific training
entrypoint. The training code in `ae/` trains the LongLive-RAG retrieval
autoencoder; the Wan generator remains frozen.

## Repository layout

```text
ae/                         LongLive-RAG retrieval AE and training code
configs/                    Portable inference and latent-corpus configs
docs/MODELS.md              Exact model files, revisions, sizes, and licenses
pipeline/                   Modified causal LongLive-RAG inference pipeline
scripts/download_models.sh  Pinned Hugging Face downloader
scripts/download_sam2.sh    Matching SAM2 Hiera-L checkpoint downloader
scripts/auto_subject_box.py SAM2 first-frame automatic subject selector
scripts/run_tethermem_pipeline.py
                             One-command A -> mask -> H pipeline
scripts/inference_tethermem.py
                             Single-prompt baseline/TetherMem inference
scripts/extract_sam2_mask.py Generic box-prompted SAM2 mask extraction
scripts/make_toy_mask.py     Synthetic code-smoke mask, not research data
scripts/evaluate_pair.py     Decode and paired pixel diagnostics
tethermem/routing.py         Frozen final A-H routing implementation
tethermem/masks.py           Mask validation and budget-aware dilation
tests/                       CPU contract and CLI tests
utils/, wan/                 Modified LongLive-RAG and Wan support code
```

No model weights, private videos, private annotations, blind-evaluation
mappings, databases, credentials, or generated outputs are included. The
ignored `models/`, `data/`, and `outputs/` directories are created locally as
needed.

## Requirements

The release was assembled against this stack:

- Python 3.10
- PyTorch 2.6.0 and torchvision 0.21.0
- CUDA 12.4
- one CUDA GPU; the original runs used an NVIDIA M403 with 143 GB VRAM
- approximately 39 GB peak VRAM observed for the instrumented canonical run
- 48 GB VRAM or more recommended for useful headroom
- 64 GB system RAM recommended
- 45 GB free disk for the full LongLive-RAG, Wan, and SAM2 download set; allow
  more for download cache and generated videos

The code deliberately disables cuDNN before model construction because the
validated environment could not initialize its cuDNN `Conv3d` path. Every
generation entrypoint performs a small bf16 CUDA `Conv3d` preflight before
loading checkpoints.

PyTorch 2.4 or newer is required for SDPA and flex-attention APIs. The exact
versions in `requirements.txt` match the environment used for this clean
release. Flash Attention 2.8.3 was installed there, but it is not installed by
default because its wheel must match PyTorch, CUDA, the compiler, and GPU.
Without it, the Wan attention helper falls back to PyTorch SDPA and may be much
slower.

## Installation

Run every command below from the repository root.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

For development and tests:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

W&B and DashScope are optional, disabled by default, and unnecessary for
TetherMem inference. Their packages are isolated in
`requirements-optional.txt`. The core workflow makes no online API calls after
the public model download.

## Download models

The downloader uses `MODEL_ROOT`, defaulting to the ignored `models/`
directory. It never passes a credential on the command line.

```bash
DRY_RUN=1 bash scripts/download_models.sh
bash scripts/download_models.sh
```

To use another disk:

```bash
export MODEL_ROOT="$PWD/local-models"
bash scripts/download_models.sh
```

The resulting layout is:

```text
${MODEL_ROOT}/
  wan_models/Wan2.1-T2V-1.3B/
  longlive_rag/checkpoints/
  longlive_rag/toydatasets/
```

The full script downloads about 38.3 GB decimal. The minimum payload used by
the default TetherMem command is about 23.6 GB: the Wan model plus
`causal_forcing.pt` and `ae_latent_mem.pt`. See [docs/MODELS.md](docs/MODELS.md)
for every included asset and pinned revision.

## CPU configuration check

This check parses the real config and CLI without importing CUDA model code or
requiring downloaded checkpoints:

```bash
python scripts/make_toy_mask.py \
  --frames 21 \
  --output outputs/smoke/toy_mask.npy

python scripts/inference_tethermem.py \
  --validate-only \
  --variant H \
  --frames 21 \
  --mask outputs/smoke/toy_mask.npy
```

The synthetic mask validates code paths only. It is not a replacement for SAM2
tracking and must not be used to support a research result.

## Minimum GPU smoke test

After downloading the models, this is the shortest supported smoke that
evicts the 12-frame local window, skips the five most recent evictions, and
reaches one eligible retrieved frame:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/inference_tethermem.py \
  --prompt "A red ceramic teapot remains centered while the camera moves slowly." \
  --variant H \
  --frames 21 \
  --seed 0 \
  --mask outputs/smoke/toy_mask.npy \
  --output outputs/smoke/tethermem_h.mp4
```

Change `CUDA_VISIBLE_DEVICES` to select a physical GPU. Inside the process it
is always addressed as `cuda:0`. A successful run writes the MP4 atomically,
decodes its first frame, proves that every patched attention layer exercised
the routing hook, and then writes `.run.json` and `.done.json` metadata.

## One-command automatic pipeline

For a new prompt, the recommended entrypoint is `run_tethermem_pipeline.py`.
The user does not need to run a separate RAG command or create a mask first.
The entrypoint runs these stages in order:

```text
prompt -> variant A reference -> SAM2 automatic first-frame box
       -> SAM2 video mask -> mask quality gate -> variant H -> A/H diagnostics
```

Complete the installation and model download sections above first. Then install
the pinned public SAM2 checkout and matching Hiera-L checkpoint once, from the
repository root:

```bash
export MODEL_ROOT="${MODEL_ROOT:-$PWD/models}"
export SAM2_ROOT="${SAM2_ROOT:-$PWD/external/sam2}"

mkdir -p external
git clone https://github.com/facebookresearch/sam2.git "$SAM2_ROOT"
git -C "$SAM2_ROOT" checkout 2b90b9f5ceec907a1c18123530e92e794ad901a4
python -m pip install -e "$SAM2_ROOT"
bash scripts/download_sam2.sh
```

For each new prompt, the complete inference workflow is one command:

```bash
export MODEL_ROOT="${MODEL_ROOT:-$PWD/models}"
export SAM2_ROOT="${SAM2_ROOT:-$PWD/external/sam2}"

python scripts/run_tethermem_pipeline.py \
  --model-root "$MODEL_ROOT" \
  --sam2-repo "$SAM2_ROOT" \
  --sam2-checkpoint "$MODEL_ROOT/sam2/sam2_hiera_large.pt" \
  --prompt "A red ceramic teapot remains centered while the camera moves slowly." \
  --frames 120 \
  --seed 0 \
  --output-dir outputs/my_teapot_run
```

For a fast end-to-end smoke use `--frames 21`; a canonical run uses 120 latent
frames. The command writes the reference video, automatic box report and
overlay, SAM2 pixel/patch masks, mask quality metadata, final H video, paired
diagnostics, and `pipeline_summary.json` below the requested output directory.
It stops before H if fewer than 95% of frames are tracked or more than 5% of
frames are held by the dropout fallback. Pass `--overwrite` only when
intentionally replacing that run's protected outputs.

The default selector is deliberately named
`sam2_amg_center_subject_prior`: it is class-agnostic and prefers a coherent,
high-quality mask near the image center. Prompts should describe one main
subject and normally keep it centered. It is not open-vocabulary detection and
cannot reliably choose between several people or objects. For a non-centered or
multi-subject prompt, keep the same one-command pipeline and override only the
first-frame box:

```bash
python scripts/run_tethermem_pipeline.py \
  --model-root "$MODEL_ROOT" \
  --sam2-repo "$SAM2_ROOT" \
  --sam2-checkpoint "$MODEL_ROOT/sam2/sam2_hiera_large.pt" \
  --prompt "A cyclist passes a red bus in a city square." \
  --frames 120 \
  --seed 0 \
  --box 180 70 520 430 \
  --output-dir outputs/cyclist_run
```

This override still performs A generation, SAM2 tracking, mask validation, H
generation, and diagnostics automatically; it only replaces the class-agnostic
first-frame selection. Use `--extra-prompts` when a moving subject needs SAM2
re-anchors. The selector JSON and overlay are retained for post-run review.

Before spending GPU time, validate the plan without models:

```bash
python scripts/run_tethermem_pipeline.py \
  --validate-only \
  --prompt "A centered red teapot." \
  --frames 21 \
  --output-dir outputs/plan_check
```

## Staged reference -> SAM2 -> TetherMem workflow

The following lower-level commands are useful when inspecting or debugging a
run. The one-command wrapper above invokes the same stages. Variant `A` first
generates the full-memory LongLive-RAG reference and also serves as the matched
baseline. The staged example uses an operator-reviewed box, SAM2 tracks the
subject, and variant `H` uses the resulting mask for retrieved-memory routing.
The reference video's pixels are not passed into variant H; the SAM2 mask is the
only artifact transferred from the reference generation.

Run all commands from the repository root in the same Bash session. The example
below is the exact prompt, seed, frame count, and box used for the verified GPU
run. Reinspect and remeasure the box if a different software stack produces a
different first frame.

### 1. Set the run identity and generate the reference

```bash
export MODEL_ROOT="${MODEL_ROOT:-$PWD/models}"
export SAM2_ROOT="${SAM2_ROOT:-$PWD/external/sam2}"
export RUN_DIR="${RUN_DIR:-outputs/teapot_full_pipeline}"
export PROMPT="A red ceramic teapot remains centered while the camera moves slowly."
export SEED=0
export LATENT_FRAMES=120
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
mkdir -p "$RUN_DIR"

python scripts/inference_tethermem.py \
  --model-root "$MODEL_ROOT" \
  --prompt "$PROMPT" \
  --variant A \
  --frames "$LATENT_FRAMES" \
  --seed "$SEED" \
  --output "$RUN_DIR/reference_longlive_rag_a.mp4"
```

`--frames` counts latent frames and must be divisible by the three-frame block
size. The canonical 120-latent-frame run decodes to 474 frames at 16 fps with
the pinned stack. Confirm that the MP4 plays and that
`reference_longlive_rag_a.done.json` has `"status": "completed"` before
continuing. Do not use a partial video as SAM2 input.

### 2. Install the matching SAM2 source and checkpoint

```bash
git clone https://github.com/facebookresearch/sam2.git "$SAM2_ROOT"
git -C "$SAM2_ROOT" checkout 2b90b9f5ceec907a1c18123530e92e794ad901a4
python -m pip install -e "$SAM2_ROOT"

DRY_RUN=1 bash scripts/download_sam2.sh
bash scripts/download_sam2.sh
```

The helper downloads the 2024-07-28 `sam2_hiera_large.pt` checkpoint to
`$MODEL_ROOT/sam2/`. It intentionally does not call the pinned SAM2 checkout's
current `download_ckpts.sh`, which downloads SAM 2.1 checkpoints that do not
match `configs/sam2/sam2_hiera_l.yaml`. The external source checkout and model
directory are ignored by Git.

### 3. Select a real first-frame subject box

Open `$RUN_DIR/reference_longlive_rag_a.mp4`, inspect frame 0 at its native
resolution, and record `(x0, y0, x1, y1)` in pixel coordinates. The verified
832x480 teapot frame used this box:

```bash
BOX=(176 82 654 426)
```

The box must satisfy `0 <= x0 < x1 <= width` and
`0 <= y0 < y1 <= height`. It should cover the whole intended subject while
excluding as much background as practical. This lower-level example retains the
reviewed box for exact staged reproduction; the recommended one-command path
uses `auto_subject_box.py` unless `--box` is supplied.

### 4. Track with SAM2 and review the mask

```bash
python scripts/extract_sam2_mask.py \
  --video "$RUN_DIR/reference_longlive_rag_a.mp4" \
  --box "${BOX[@]}" \
  --sam2-repo "$SAM2_ROOT" \
  --sam2-config configs/sam2/sam2_hiera_l.yaml \
  --sam2-checkpoint "$MODEL_ROOT/sam2/sam2_hiera_large.pt" \
  --output "$RUN_DIR/subject_patch.npy" \
  --raw-output "$RUN_DIR/subject_patch_raw.npy" \
  --pixel-output "$RUN_DIR/subject_pixel_mask.npy" \
  --metadata "$RUN_DIR/subject_mask.json" \
  --overlay-dir "$RUN_DIR/sam2_overlays"
```

Print the tracking summary:

```bash
python - "$RUN_DIR/subject_mask.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    report = json.load(handle)
keys = (
    "decoded_frames",
    "patch_mask_shape",
    "sam2_tracked_fraction",
    "held_forward",
    "held_backward",
    "mean_pixel_area_fraction",
    "consecutive_mask_iou",
)
print({key: report[key] for key in keys})
PY
```

Open `sam2_overlays/early.png`, `middle.png`, and `late.png`. A tracked fraction
of 1.0 and high consecutive IoU are useful diagnostics, but they do not prove
that the mask follows the correct object. Reject masks with subject loss,
background leakage, or unexplained area jumps. Empty tracker frames are held
from a valid mask by default and counted in `held_forward`/`held_backward`; a
moving subject with held frames should normally be re-anchored. Optional
re-anchor JSON has the form below and is passed with
`--extra-prompts "$RUN_DIR/reanchors.json"` when rerunning the same command:

```json
[
  [237, [x0, y0, x1, y1]],
  [395, [x0, y0, x1, y1]]
]
```

### 5. Generate variant H from the reviewed mask

```bash
python scripts/inference_tethermem.py \
  --model-root "$MODEL_ROOT" \
  --prompt "$PROMPT" \
  --variant H \
  --frames "$LATENT_FRAMES" \
  --seed "$SEED" \
  --mask "$RUN_DIR/subject_patch.npy" \
  --output "$RUN_DIR/tethermem_h_sam2.mp4"
```

A successful canonical H run records nonzero `retrieval_events`, a positive and
equal `routing_hook_min`/`routing_hook_max`, a decodable MP4, and a completed
marker. Inspect the final video itself; hook counts do not establish visual
quality.

### 6. Run the matched technical comparison

```bash
python scripts/evaluate_pair.py \
  --baseline "$RUN_DIR/reference_longlive_rag_a.mp4" \
  --tethermem "$RUN_DIR/tethermem_h_sam2.mp4" \
  --output "$RUN_DIR/pair_diagnostics.json"
```

Variant A ignores mask routing, so the reference generated in step 1 is the
matched A baseline when prompt, seed, config, model files, GPU, and software
stack remain unchanged. `evaluate_pair.py` checks decoding, frame count, shape,
pixel difference, and frame-to-frame change. These are technical diagnostics,
not perceptual or semantic metrics. Human inspection remains required;
VBench-Long is not bundled.

The frozen experimental implementation indexes mask row `q_global` directly.
SAM2 emits one row per decoded video frame (474 rows here), while `q_global` is
a latent-frame index (120 rows consumed here); no factor-of-four temporal
resampling is applied. This preserves the implementation that produced the
reported runs, but it is not pixel/latent-perfect temporal alignment.

### Verified public example

On 2026-08-18, the automatic pipeline code committed as `d487f94` completed
both a short smoke and a full run on one NVIDIA M403 with PyTorch 2.6.0+cu124:

| Stage | Observed result |
| --- | --- |
| one-command automatic smoke | 21 latent frames; automatic box `[179,82,650,426]`; 81/81 tracked frames; consecutive IoU 0.9932; quality gate passed; A/H outputs and diagnostics completed |
| automatic full-run reference A | 120 latent frames; 474 decoded frames; 832x480; 16 fps; 29.625 s; 34 retrieval events; 161.77 s runtime |
| automatic first-frame selection | 19 SAM2 candidates; center-subject selector chose `[179,85,653,414]`; selection overlay visually covered the complete teapot |
| automatic SAM2 tracking | 474/474 frames tracked; no held frames; patch shape `[474,30,52]`; mean area 0.2838; consecutive IoU 0.9905; early/middle/late overlays visually accepted |
| automatic full-run variant H | 120 latent frames; 474 decoded nonblank frames; 34 retrieval events; 30 patched modules; 170 routing calls per module; 280.70 s runtime |
| paired diagnostic | matching frame count/rate/shape; normalized mean absolute pixel difference 0.1132; no perceptual-quality claim |

The final H video's first, middle, and last decoded frames were also directly
inspected and remained visible with the intended red teapot. The optional SAM2
connected-components extension was unavailable in that environment, so
upstream hole-filling post-processing was skipped with its documented fallback.
The base tracker and quality gate still completed.

This public example verifies the automatic end-to-end execution path for one
centered, single-subject prompt. It does not verify arbitrary multi-subject
prompts, reproduce private evaluations, or demonstrate that H is perceptually
superior to A. Videos, masks, and run metadata remain under the ignored
`outputs/` directory and are not part of Git or the release ZIP.

## Latent corpus generation

This stage belongs to LongLive-RAG AE training, not TetherMem routing. It uses
`longlive_base.pt`, `longlive_lora.pt`, and
`vidprom_filtered_extended.txt`, all downloaded by the model script.

Single GPU:

```bash
GPUS=0 NGPU=1 PYTHON_BIN=python bash generate_latent.sh
```

Multiple selected GPUs:

```bash
GPUS=0,1,2,3 NGPU=4 PYTHON_BIN=python bash generate_latent.sh
```

The output directory comes from `configs/generate_latent.yaml` and defaults to
`data/generated_latents/`. Each worker receives a disjoint deterministic shard.
Latent tensors and optional verification videos are atomically materialized and
are ignored by Git.

## Retrieval AE training

The standard training command is:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHON_BIN=python bash train_ae_delta.sh
```

Or override data and hyperparameters explicitly:

```bash
CUDA_VISIBLE_DEVICES=0 python -m ae.train \
  --config ae/configs/ae_delta.yaml \
  --data_dir data/generated_latents \
  --gpu 0 \
  --disable_wandb true
```

The objective combines latent reconstruction, Window Temporal Delta, and
trajectory-smoothing losses. W&B is off unless explicitly enabled. Checkpoints
are written atomically. The existing resume option restores model, optimizer,
scaler, and epoch only; because it does not restore dataloader position or RNG
state, it is a warm resume rather than a strict bit-exact resume.

To use a newly trained AE for inference, set
`model_kwargs.ae_ckpt` in a copy of `configs/tethermem.yaml`. Do not overwrite
the downloaded public checkpoint when comparing runs.

## Prompt, seed, config, and outputs

- `--prompt` is passed directly to the Wan text encoder; no remote prompt
  extension is enabled.
- `--seed` seeds Python, NumPy, and PyTorch before noise generation.
- `configs/tethermem.yaml` defines the backbone, denoising schedule, local
  window, sink, retrieval memory size, recency guard, and routing defaults.
- `--frames` overrides only `num_output_frames`.
- `--output` is the final MP4. Its parent directory is created automatically.
- `run_tethermem_pipeline.py --output-dir` is the parent for the reference,
  automatic selection report, masks, overlays, final H video, pair diagnostics,
  and `pipeline_summary.json`.
- `.run.json` records executable, library, GPU, checkpoint, config, revision,
  and status information. `.done.json` is written only after media decoding and
  routing checks pass.
- Passing `--overwrite` atomically replaces an existing output. Without it, the
  command refuses to overwrite.

Outputs for different prompts, seeds, configs, and variants should use distinct
paths. The launcher does not silently mix partial runs.

## Failure modes

### CPU-only machine

Run `--validate-only`, tests, mask-shape checks, downloader dry-run, and paired
video diagnostics. Full inference, latent generation, and SAM2 tracking require
CUDA. The launcher exits instead of pretending to run a CPU substitute.

### CUDA device is not visible

Check the device nodes, `nvidia-smi`, and a small allocation. The launcher also
runs bf16 `Conv3d` with cuDNN disabled. A driver attach failure or CUDA error is
an environment failure; selecting a smaller or different rank count is not an
equivalent successful run.

### Out of memory

Keep the default low-memory mode. Close other GPU processes and use a GPU with
at least the observed memory requirement. Reducing `--frames` below 21 prevents
the default smoke from reaching an eligible retrieved history frame
(`recent_exclude=5`). Reducing the canonical 120-frame run
changes the experiment and must be reported as a short smoke, not a full result.

### Download failure

Rerun `scripts/download_models.sh`; Hugging Face local-directory downloads are
resumable. Rerun `scripts/download_sam2.sh` for the matching Hiera-L checkpoint;
it resumes a retained `.part` file when possible and renames only after a
successful transfer. Check free disk, `hf`/`curl` availability, and network
access. `DRY_RUN=1` shows the pinned commands without downloading. Do not move
partial assets into the final layout manually.

### Mask shape or tracking failure

The runtime requires at least as many mask rows as latent frames and exactly
`30x52` spatial cells. Inspect SAM2 overlays and metadata. A syntactically valid
mask is not automatically a scientifically valid subject track.

### Automatic subject selection failure

The one-command entrypoint is class-agnostic: it selects a high-quality SAM2
candidate near the first-frame center. If the prompt contains several plausible
subjects, a subject is off-center, or the selected overlay is wrong, rerun the
same command with `--box X0 Y0 X1 Y1`. The A generation is still performed
inside the wrapper; only the first-frame selection is overridden. A failed mask
quality gate stops before H and preserves its diagnostic files for inspection.

## Verification scope

The release acceptance record is in [AUDIT_REPORT.md](AUDIT_REPORT.md). CPU
compilation, imports, unit tests, downloader dry-run, Git checks, and secret
scans are reproducible without weights. A full GPU inference is only marked as
verified there if it was actually executed against the downloaded model layout.

The original private/blind evaluation packages, prompt assignments, exact
generated masks, and result videos were deliberately excluded. Therefore this
repository supports running the public method and matched new A/H comparisons,
but it does not claim that the original private evaluation table can be
regenerated from this repository alone.

Bit-exact output across GPU models is not guaranteed. Attention kernels,
floating-point reduction order, compiler versions, and CUDA/PyTorch builds can
produce numerical differences even with the same prompt, seed, config, and
checkpoints. Compare A and H on the same machine and software stack.

## Security and data policy

This repository contains no real API keys, tokens, passwords, cookies,
invitations, private annotation mappings, databases, model weights, large
datasets, or private videos. Public model downloads are runtime assets under
`MODEL_ROOT` and are ignored by Git. No external credential is stored in source,
configuration, documentation, output metadata, or command-line arguments.

## Citation and licenses

This release contains modified code from LongLive-RAG, LongLive, Self-Forcing,
and Wan. The repository source and the referenced LongLive-RAG, LongLive, and
Wan releases are Apache-2.0; model users must also read each Hugging Face model
card. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for provenance and
[docs/MODELS.md](docs/MODELS.md) for revisions.

```bibtex
@article{longliverag2026,
  title   = {LongLive-RAG: A General Retrieval-Augmented Framework for Long Video Generation},
  author  = {Hu, Qixin and Yang, Shuai and Huang, Wei and Han, Song and Chen, Yukang},
  journal = {arXiv preprint arXiv:2606.02553},
  year    = {2026}
}

@inproceedings{longlive2026,
  title     = {LongLive: Real-time Interactive Long Video Generation},
  author    = {Yang, Shuai and Huang, Wei and Chu, Ruihang and Xiao, Yicheng and others},
  booktitle = {ICLR},
  year      = {2026}
}

@article{wan2025,
  title   = {Wan: Open and Advanced Large-Scale Video Generative Models},
  author  = {Wan Team and Wang, Ang and Ai, Baole and Wen, Bin and others},
  journal = {arXiv preprint arXiv:2503.20314},
  year    = {2025}
}
```
