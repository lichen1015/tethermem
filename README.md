# TetherMem

TetherMem is an inference-time spatial memory-routing method for long-video
generation. It keeps retrieved subject memory stable while allowing background
memory to evolve, without retraining the video generator.

This repository provides a complete public inference workflow built on
[LongLive-RAG](https://github.com/qixinhu11/LongLive-RAG):

```text
text prompt
  -> LongLive-RAG variant A reference
  -> automatic SAM2 subject selection and tracking
  -> mask quality gate
  -> TetherMem variant H generation
  -> matched A/H diagnostics
```

After the one-time installation and model download, a new prompt is processed
end to end with one command. Users do not need to run LongLive-RAG separately,
prepare a mask manually, or invoke SAM2 as an independent stage.

## Highlights

- **One-command inference:** reference generation, subject-mask construction,
  TetherMem generation, and diagnostics are combined in one entrypoint.
- **Training-free routing:** TetherMem changes retrieved-memory attention at
  inference time and does not train or fine-tune the generator.
- **Automatic subject masks:** SAM2 proposes and tracks a centered main subject;
  an explicit box can be supplied for difficult scenes.
- **Matched comparison:** variant A and TetherMem variant H share the same
  prompt, seed, backbone, configuration, and machine.
- **Clean release:** model weights, generated videos, private evaluations,
  credentials, and local paths are not included in Git.

## Method

LongLive-RAG retrieves historical latent frames and inserts their keys and
values between the attention sink and the local causal window. TetherMem changes
only the retrieved-memory self-attention path:

1. Subject and background queries are routed separately.
2. Every retrieved frame uses its own tracked subject mask.
3. Subject memory remains strongly anchored.
4. Old background memory is gradually released with a configurable floor.

The public default is the final TetherMem-v2 `H` variant. The matched
LongLive-RAG full-memory baseline is variant `A`. The default stack uses:

- `Wan-AI/Wan2.1-T2V-1.3B`
- `causal_forcing.pt`
- `ae_latent_mem.pt`
- SAM2 Hiera-L (`sam2_hiera_large.pt`)
- no LoRA adapter

Implementation details are in [`tethermem/routing.py`](tethermem/routing.py)
and [`configs/tethermem.yaml`](configs/tethermem.yaml).

## Quick start

Run all commands from the repository root.

### Requirements

- Linux with an NVIDIA CUDA GPU
- Python 3.10
- PyTorch 2.6.0 and torchvision 0.21.0
- CUDA 12.4
- 48 GB GPU memory recommended
- 64 GB system memory recommended
- at least 45 GB free disk space; 65–80 GB is safer when download caches are
  stored separately

The validated full run used one NVIDIA M403. Other recent CUDA GPUs may work,
but output is not guaranteed to be bit-identical across hardware or software
stacks.

### 1. Install the environment

```bash
python3.10 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

Install the pinned SAM2 source once:

```bash
mkdir -p external
git clone https://github.com/facebookresearch/sam2.git external/sam2
git -C external/sam2 checkout 2b90b9f5ceec907a1c18123530e92e794ad901a4
python -m pip install -e external/sam2
```

### 2. Download the public models

```bash
bash scripts/download_models.sh
bash scripts/download_sam2.sh
```

The default layout is created automatically:

```text
models/
├── wan_models/Wan2.1-T2V-1.3B/
├── longlive_rag/checkpoints/
├── longlive_rag/toydatasets/
└── sam2/sam2_hiera_large.pt
```

The complete download is approximately 39.2 GB. Model revisions, individual
files, licenses, disk estimates, dry-run commands, and custom `MODEL_ROOT`
usage are documented in [`docs/MODELS.md`](docs/MODELS.md).

### 3. Run a new prompt

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_tethermem_pipeline.py \
  --prompt "A red ceramic teapot remains centered while the camera moves slowly." \
  --frames 120 \
  --seed 0 \
  --output-dir outputs/teapot
```

That single command automatically:

1. generates the matched LongLive-RAG variant A reference;
2. finds a first-frame SAM2 subject candidate;
3. tracks the subject through the reference video;
4. validates mask coverage and tracker stability;
5. generates TetherMem variant H;
6. writes the matched A/H diagnostics and run summary.

No intermediate command or manual directory change is required.

## Outputs

The example above writes everything below `outputs/teapot/`:

| Output | Description |
| --- | --- |
| `reference_longlive_rag_a.mp4` | matched LongLive-RAG variant A reference |
| `auto_subject_overlay.png` | automatically selected first-frame subject |
| `subject_box.json` | selection method and first-frame box |
| `subject_pixel_mask.npy` | decoded-frame SAM2 mask |
| `subject_patch.npy` | spatial mask consumed by TetherMem |
| `subject_mask.json` | tracking and mask-quality statistics |
| `sam2_overlays/` | early, middle, and late mask previews |
| `tethermem_h.mp4` | final TetherMem variant H video |
| `pair_diagnostics.json` | bounded technical A/H comparison |
| `pipeline_summary.json` | complete pipeline status and artifact paths |

Generated outputs are ignored by Git.

## Subject selection

The default selector is class-agnostic and center-biased. It is designed for a
prompt with one clearly visible main subject near the image center. Always
inspect `auto_subject_overlay.png` and the images under `sam2_overlays/`.

For an off-center subject or a scene with several plausible objects, keep the
same one-command pipeline and provide the intended first-frame box:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_tethermem_pipeline.py \
  --prompt "A cyclist passes a red bus in a city square." \
  --frames 120 \
  --seed 0 \
  --box 180 70 520 430 \
  --output-dir outputs/cyclist
```

Only the automatic first-frame selection is replaced. Reference generation,
SAM2 tracking, the quality gate, TetherMem inference, and diagnostics remain
automatic.

## Fast validation

Validate paths and arguments without loading models or using a GPU:

```bash
python scripts/run_tethermem_pipeline.py \
  --validate-only \
  --prompt "A centered red teapot." \
  --frames 21 \
  --output-dir outputs/plan_check
```

Install the development dependencies and run the CPU test suite with:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

For a short real-model pipeline smoke, change the normal command to
`--frames 21`. Frame counts must be divisible by three, and 21 is the minimum
that reaches eligible retrieved history under the default configuration.

## Verified public run

The complete automatic workflow was verified on 2026-08-18 with the public
models and one centered teapot prompt:

| Stage | Result |
| --- | --- |
| variant A reference | 120 latent frames, 474 decoded frames, 832×480, 16 fps |
| automatic selection | 19 SAM2 candidates; selected box `[179,85,653,414]` |
| SAM2 tracking | 474/474 frames tracked, no held frames, consecutive IoU 0.9905 |
| TetherMem H | 474 decoded nonblank frames, 34 retrieval events, all 30 patched attention modules exercised |
| tests | 16 passed in the clean release and extracted release ZIP |

This verifies the end-to-end execution path. Pixel diagnostics do not establish
perceptual quality, and this single example does not guarantee correct automatic
selection for arbitrary multi-subject prompts.

## Repository layout

```text
configs/                       canonical inference configuration
pipeline/                      modified causal inference pipeline
tethermem/                     TetherMem masks and routing implementation
scripts/run_tethermem_pipeline.py
                               recommended end-to-end entrypoint
scripts/inference_tethermem.py component-level A/H inference
scripts/download_models.sh     pinned LongLive-RAG and Wan downloader
scripts/download_sam2.sh       matching SAM2 checkpoint downloader
ae/                            upstream retrieval-AE training utilities
utils/, wan/                   LongLive-RAG and Wan support code
tests/                         CPU contract and CLI tests
docs/MODELS.md                 public assets, revisions, sizes, and licenses
REPRODUCIBILITY.md             detailed method and reproduction boundaries
AUDIT_REPORT.md                release audit and verification record
```

Normal users should start with `scripts/run_tethermem_pipeline.py`. The
component scripts and training utilities are retained for inspection and
advanced development; they are not required for the standard TetherMem
inference workflow.

## Scope and limitations

- TetherMem routing is inference-only. The included AE training utilities are
  inherited from LongLive-RAG and are not part of the normal workflow.
- Automatic selection is not open-vocabulary grounding. Use `--box` when the
  center-subject prior selects the wrong object.
- A syntactically valid or temporally smooth mask does not prove semantic
  correctness; inspect the saved overlays.
- Exact videos may differ across GPU models, PyTorch/CUDA versions, and
  attention kernels. Compare A and H on the same machine.
- Private prompts, blind-evaluation mappings, human annotations, original
  experiment videos, and model weights are intentionally excluded.
- The repository reproduces public inference and matched new A/H runs; it does
  not recreate the excluded private evaluation table.

Detailed boundaries and the frozen experimental behavior are recorded in
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md). Release checks are recorded in
[`AUDIT_REPORT.md`](AUDIT_REPORT.md).

## Acknowledgements

We thank the following open-source projects for providing the foundations used
by this implementation:

- [LongLive-RAG](https://github.com/qixinhu11/LongLive-RAG)
- [LongLive](https://github.com/NVlabs/LongLive)
- [Self-Forcing](https://github.com/guandeh17/Self-Forcing)
- [Causal-Forcing](https://github.com/thu-ml/Causal-Forcing)
- [Wan2.1](https://github.com/Wan-Video/Wan2.1)
- [SAM2](https://github.com/facebookresearch/sam2)
- [FramePack](https://github.com/lllyasviel/FramePack)

See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for retained source and
license notices.

## License

TetherMem's original contributions are released under the
[MIT License](LICENSE). Third-party-derived source, downloaded models, and
external repositories remain subject to their respective licenses; see
[Third-party notices](THIRD_PARTY_NOTICES.md).
