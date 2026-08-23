<p align="center">
  <img src="assets/tethermem-banner.png" alt="TetherMem: Tether the Subject, Release the Scene" width="100%" />
</p>

<h1 align="center">TetherMem</h1>

<p align="center">
  <strong>Tether the Subject, Release the Scene</strong><br />
  Query-Aware Memory Routing for Long-Horizon Autoregressive Video Generation
</p>

<p align="center">
  <a href="https://lichen1015.github.io/tethermem/"><img src="https://img.shields.io/badge/Project-Page-2786ff?style=flat-square&labelColor=06101a" alt="Project page" /></a>
  <img src="https://img.shields.io/badge/arXiv-2026%20preprint-b31b1b?style=flat-square" alt="2026 arXiv preprint" />
  <img src="https://img.shields.io/badge/Training--free-Inference--time-40dfff?style=flat-square&labelColor=06101a" alt="Training-free inference" />
  <img src="https://img.shields.io/badge/Backbone-Wan2.1--T2V--1.3B-8b73ff?style=flat-square&labelColor=06101a" alt="Wan2.1 T2V 1.3B" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2ee6a6?style=flat-square&labelColor=06101a" alt="MIT license" /></a>
</p>

<p align="center">
  <a href="#method-at-a-glance">Method</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#required-models">Models</a> ·
  <a href="https://lichen1015.github.io/tethermem/#demo">Video demos</a> ·
  <a href="#citation">Citation</a>
</p>

TetherMem is a **training-free, inference-time memory router** for long-horizon
autoregressive video generation. It keeps identity-bearing history available to
subject queries while allowing scene queries to favor recent background states.
The video generator, retrieval encoder, and all released checkpoints remain
frozen.

| Frozen generator | Query-aware memory | One-command reproduction |
| :---: | :---: | :---: |
| No fine-tuning or LoRA | Subject and scene queries read history differently | Reference -> SAM2 masks -> TetherMem -> diagnostics |

## Method at a glance

<p align="center">
  <img src="assets/tethermem-method-overview.png" alt="End-to-end TetherMem architecture" width="100%" />
</p>

Long-video memory has two competing jobs: preserving a subject requires
long-range evidence, while scene progression requires the model to release stale
background states. TetherMem resolves the conflict inside attention:

1. **Regional routing** separates subject and background reads using a
   time-aligned subject track.
2. **Recency routing** keeps identity memory open while shifting scene queries
   toward newer background states.
3. **Normalized routing** applies the positive prior inside softmax, preserving
   the attention budget rather than adding an unnormalized residual.

<p align="center">
  <img src="assets/tethermem-memory-routing.png" alt="Frame-level memory selection compared with TetherMem query-conditioned routing" width="100%" />
</p>

The public default is the final TetherMem-v2 **variant H**. Variant **A** is the
matched LongLive-RAG full-memory reference. The routing implementation is in
[`tethermem/routing.py`](tethermem/routing.py), with the canonical configuration
in [`configs/tethermem.yaml`](configs/tethermem.yaml).

## Training-free by design

Reproducing TetherMem requires released model weights, but it does **not**
require a TetherMem training stage:

- no generator fine-tuning;
- no TetherMem LoRA adapter;
- no optimizer or backward pass during inference;
- no retraining of the released retrieval autoencoder.

The `ae/` training utilities are retained from LongLive-RAG for research and
inspection. They are not used by the standard TetherMem pipeline.

## Quick start

Run all commands from the repository root.

### 1. Create the environment

The validated stack uses Linux, Python 3.10, CUDA 12.4, PyTorch 2.6.0, and
torchvision 0.21.0. A 48 GB CUDA GPU and 64 GB of system memory are recommended
for the default long-horizon run.

```bash
python3.10 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

Install the pinned SAM2 source used by the automatic subject-mask pipeline:

```bash
mkdir -p external
git clone https://github.com/facebookresearch/sam2.git external/sam2
git -C external/sam2 checkout 2b90b9f5ceec907a1c18123530e92e794ad901a4
python -m pip install -e external/sam2
```

### 2. Download the models

```bash
bash scripts/download_models.sh
bash scripts/download_sam2.sh
```

The two scripts download only the standard inference assets listed below. Set
`MODEL_ROOT=/path/to/models` before running them to use a shared model directory.

## Required models

| Component | Required asset | Official source | Default local path |
| --- | --- | --- | --- |
| Video foundation model | complete Wan2.1-T2V-1.3B repository | [Wan-AI/Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a) | `models/wan_models/Wan2.1-T2V-1.3B/` |
| Frozen AR generator | `checkpoints/causal_forcing.pt` | [qixinhu11/LongLive-RAG](https://huggingface.co/qixinhu11/LongLive-RAG/tree/aaafe325726e0204ada9d1f019356fde97e08c2e) | `models/longlive_rag/checkpoints/causal_forcing.pt` |
| Retrieval encoder | `checkpoints/ae_latent_mem.pt` | [qixinhu11/LongLive-RAG](https://huggingface.co/qixinhu11/LongLive-RAG/tree/aaafe325726e0204ada9d1f019356fde97e08c2e) | `models/longlive_rag/checkpoints/ae_latent_mem.pt` |
| Subject tracking | SAM2 Hiera-L (`sam2_hiera_large.pt`) | [official SAM2 checkpoint](https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt) | `models/sam2/sam2_hiera_large.pt` |

The standard full pipeline is approximately **24.5 GB**. It does not use
`self_forcing.pt`, `longlive_base.pt`, `longlive_lora.pt`, prompt lists, or the
LongLive-RAG toy latent dataset. Those assets belong to optional upstream
baseline and AE-development workflows. Exact revisions, file sizes, and license
notes are recorded in [`docs/MODELS.md`](docs/MODELS.md).

Expected layout:

```text
models/
├── wan_models/Wan2.1-T2V-1.3B/
├── longlive_rag/checkpoints/
│   ├── causal_forcing.pt
│   └── ae_latent_mem.pt
└── sam2/sam2_hiera_large.pt
```

### 3. Generate a matched pair

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_tethermem_pipeline.py \
  --prompt "A red ceramic teapot remains centered while the camera moves slowly." \
  --frames 120 \
  --seed 0 \
  --output-dir outputs/teapot
```

This one command runs the complete public workflow:

```text
LongLive-RAG variant A reference
  -> automatic SAM2 subject selection and tracking
  -> mask-quality check
  -> TetherMem variant H generation
  -> matched A/H diagnostics
```

For an off-center subject or a scene with several plausible subjects, provide
the intended first-frame box while keeping the same pipeline:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_tethermem_pipeline.py \
  --prompt "A cyclist passes a red bus in a city square." \
  --frames 120 \
  --seed 0 \
  --box 180 70 520 430 \
  --output-dir outputs/cyclist
```

## Outputs

The pipeline writes the matched videos and the mask/routing diagnostics below
the chosen output directory:

| Output | Description |
| --- | --- |
| `reference_longlive_rag_a.mp4` | matched LongLive-RAG full-memory reference |
| `tethermem_h.mp4` | TetherMem variant H result |
| `auto_subject_overlay.png` | selected first-frame subject |
| `sam2_overlays/` | early, middle, and late tracking previews |
| `subject_patch.npy` | patch-space subject mask consumed by TetherMem |
| `subject_mask.json` | tracking and mask statistics |
| `pair_diagnostics.json` | matched A/H technical diagnostics |
| `pipeline_summary.json` | commands, status, and artifact paths |

See the [project page](https://lichen1015.github.io/tethermem/#demo) for
side-by-side long-horizon videos and the full paper visualizations.

## Validation

Check paths and arguments without loading a model:

```bash
python scripts/run_tethermem_pipeline.py \
  --validate-only \
  --frames 21 \
  --output-dir outputs/plan_check
```

Check that the standard inference weights are present:

```bash
python scripts/inference_tethermem.py \
  --validate-only \
  --require-models \
  --variant A \
  --frames 21
```

Run the CPU test suite with:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

## Repository layout

```text
configs/                       canonical inference configurations
pipeline/                      autoregressive inference pipeline
tethermem/                     mask handling and query-aware routing
scripts/run_tethermem_pipeline.py
                               recommended end-to-end entrypoint
scripts/inference_tethermem.py component-level A/H inference
scripts/download_models.sh     pinned minimal inference-weight downloader
scripts/download_sam2.sh       matching SAM2 Hiera-L downloader
ae/                            optional upstream retrieval-AE utilities
utils/, wan/                   LongLive-RAG and Wan support code
tests/                         CPU contracts and CLI tests
docs/MODELS.md                 model sources, revisions, sizes, and licenses
REPRODUCIBILITY.md             frozen settings and reproduction details
page/                          static project page and paper demos
.github/workflows/deploy-pages.yml
                               GitHub Pages deployment
```

For implementation details and evaluation boundaries, see
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md). Third-party source and model notices
are in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

### Project page maintenance

The project page is plain static HTML in [`page/`](page/). Preview it locally
from the repository root with:

```bash
python -m http.server 8000 --directory page
```

Pushing `main` publishes that directory to
[`lichen1015.github.io/tethermem`](https://lichen1015.github.io/tethermem/)
through the Pages workflow. Page assets use relative paths so the same files
work locally and under the repository URL.

## Acknowledgements

TetherMem builds on
[LongLive-RAG](https://github.com/qixinhu11/LongLive-RAG),
[LongLive](https://github.com/NVlabs/LongLive),
[Causal-Forcing](https://github.com/thu-ml/Causal-Forcing),
[Wan2.1](https://github.com/Wan-Video/Wan2.1), and
[SAM2](https://github.com/facebookresearch/sam2).

## License

TetherMem's original contributions are released under the
[MIT License](LICENSE). Third-party-derived source and downloaded models remain
subject to their upstream licenses; see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Citation

If TetherMem is useful in your work, please cite the 2026 arXiv preprint. The
arXiv identifier will be added after posting.

```bibtex
@article{li2026tethermem,
  title  = {Tether the Subject, Release the Scene: Query-Aware Memory Routing for Long-Horizon Autoregressive Video Generation},
  author = {Li, Chen and Zhang, Peng and Zhou, Hanyu and Zuo, Jialong and Wang, Fei and Zhou, Daiguo and Sang, Nong and Gao, Changxin},
  year   = {2026},
  note   = {arXiv preprint}
}
```
