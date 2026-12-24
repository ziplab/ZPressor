<div align="center">
  <img src="assets/logo.svg" alt="ZPressor Logo" width="76">
  <h1>ZPressor &amp; ZPressor++</h1>
  <p><strong>Bottleneck-Aware Multi-View Compression for Scalable Feed-Forward NVS</strong></p>
  <p>
    <a href="https://github.com/ziplab/ZPressor"><img src="https://img.shields.io/github/stars/ziplab/ZPressor?style=for-the-badge&logo=github&color=1f2328" alt="GitHub Stars"></a>
    <img src="https://img.shields.io/badge/PyTorch-2.5+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
    <a href="https://huggingface.co/lhmd/ZPressor"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Models-HuggingFace-FFD21E?style=for-the-badge&labelColor=2b2d42" alt="Models"></a>
    <a href="https://huggingface.co/datasets/lhmd/re10k_torch"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Datasets-RE10K%20%26%20ACID-FF8C00?style=for-the-badge&labelColor=2b2d42" alt="Datasets"></a>
  </p>
</div>

---

<div align="center">
  <h2>ZPressor++: Adaptive Bottleneck-Aware Compression for Scalable Feed-Forward NVS</h2>
  <p>
    <a href="https://lhmd.top">Weijie Wang</a><sup>*</sup> ·
    <a href="https://donydchen.github.io">Donny Y. Chen</a> ·
    <a href="https://steve-zeyu-zhang.github.io">Zeyu Zhang</a> ·
    <a href="https://openreview.net/profile?id=~Duochao_Shi1">Duochao Shi</a> ·
    <a href="https://github.com/AkideLiu">Akide Liu</a> ·
    <a href="https://scholar.google.com/citations?user=Y3SBBWMAAAAJ&hl=en">Biao Wu</a> ·
    <a href="https://jianfei-cai.github.io">Jianfei Cai</a> ·
    <a href="https://bohanzhuang.github.io">Bohan Zhuang</a>
  </p>
  <p>
    <a href="https://arxiv.org/abs/2612.38455"><img src="https://img.shields.io/badge/arXiv-2612.38455-b31b1b?style=flat&logo=arxiv&logoColor=white" alt="ZPressor++ Paper"></a>
    <a href="https://lhmd.top/zpressorpp/"><img src="https://img.shields.io/badge/Project%20Page-ZPressor%2B%2B-0ea5e9?style=flat&logo=googlechrome&logoColor=white" alt="ZPressor++ Project Page"></a>
    <a href="./zpressor_pp"><img src="https://img.shields.io/badge/Code-zpressor__pp-16a34a?style=flat&logo=github&logoColor=white" alt="ZPressor++ Code"></a>
    <a href="https://huggingface.co/lhmd/ZPressor"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Checkpoints-6%20Backbones-f59e0b?style=flat" alt="ZPressor++ Models"></a>
  </p>
  <p>
    <img src="assets/teaser.png" alt="ZPressor++ Teaser" width="100%">
  </p>
</div>

---

<div align="center">
  <h2>ZPressor: Bottleneck-Aware Compression for Scalable Feed-Forward 3DGS</h2>
  <p>
    <a href="https://lhmd.top">Weijie Wang</a> ·
    <a href="https://donydchen.github.io">Donny Y. Chen</a> ·
    <a href="https://steve-zeyu-zhang.github.io">Zeyu Zhang</a> ·
    <a href="https://openreview.net/profile?id=~Duochao_Shi1">Duochao Shi</a> ·
    <a href="https://github.com/AkideLiu">Akide Liu</a> ·
    <a href="https://bohanzhuang.github.io">Bohan Zhuang</a>
  </p>
  <p>
    <img src="https://img.shields.io/badge/NeurIPS-2025-7c3aed?style=flat" alt="NeurIPS 2025">
    <a href="https://arxiv.org/abs/2505.23734"><img src="https://img.shields.io/badge/arXiv-2505.23734-b31b1b?style=flat&logo=arxiv&logoColor=white" alt="ZPressor Paper"></a>
    <a href="https://lhmd.top/zpressor"><img src="https://img.shields.io/badge/Project%20Page-ZPressor-0ea5e9?style=flat&logo=googlechrome&logoColor=white" alt="ZPressor Project Page"></a>
    <a href="./zpressor"><img src="https://img.shields.io/badge/Code-zpressor-2563eb?style=flat&logo=github&logoColor=white" alt="ZPressor Code"></a>
    <a href="https://huggingface.co/lhmd/ZPressor"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Checkpoints-3%20Backbones-f59e0b?style=flat" alt="ZPressor Models"></a>
  </p>
  <p>
    <img src="https://lhmd.top/zpressor/assets/teaser.jpg" alt="ZPressor Teaser" width="100%">
  </p>
</div>

## News
- **ZPressor++ Release:** Unified, pose-free, single-checkpoint elastic compression (`zpressor_pp/`) across **6 backbones** (**DepthSplat**, **MVSplat**, **pixelSplat**, **CLiFT**, **LagerNVS**, **LVSM**) up to **120 views**.
- **11/03/26 Update:** Preprocessed datasets available on HuggingFace ([RE10K](https://huggingface.co/datasets/lhmd/re10k_torch) and [ACID](https://huggingface.co/datasets/lhmd/acid_torch)).
- **29/09/25 Update:** Check out our [VolSplat](https://github.com/ziplab/VolSplat) for voxel-aligned feed-forward 3DGS.
- **09/06/25 Update:** Check out our [PM-Loss](https://github.com/aim-uofa/PM-Loss) for point-map regularized feed-forward 3DGS.

## Architecture

### ZPressor++

<p align="center">
  <img src="assets/pipeline.png" alt="ZPressor++ Architecture" width="100%">
</p>

### ZPressor (NeurIPS 2025)

<p align="center">
  <img src="https://lhmd.top/zpressor/assets/pipeline.jpg" alt="ZPressor Architecture" width="100%">
</p>

## Repository Structure

```text
ZPressor/
├── zpressor_pp/          # ZPressor++ (pose-free, single-checkpoint elastic compression)
│   ├── kernel.py         # Multi-scale spherical RBF kernel S, spectral-entropy sizing A*, anchor & Top-M selection
│   ├── blocks.py         # Ratio-conditioned AdaLN-Zero + rank-1 FlashAttention-2 log-affinity blocks
│   ├── compressor.py     # ZPressorPPCompressor, ZPressorPPConfig, ZPressorPPDropIn
│   ├── adapters.py       # Backbone adapters (Explicit3DGS, LagerNVS, LVSM, CLiFT)
│   ├── losses.py         # Variational IB KL regularization & optional quality-gated distillation
│   ├── zpressor_compat.py# Checkpoint loader for NeurIPS 2025 ZPressor baseline comparisons
│   └── utils.py          # Multi-view sampling and diagnostic helpers
├── zpressor/             # ZPressor (NeurIPS 2025, pose-based / K-means multi-view compression)
│   ├── zpressor.py       # ZPressor module (FPS / K-means grouping + multi-layer anchor-support compression)
│   ├── attention.py      # Cross-attention and self-attention blocks for anchor/support fusion
│   └── utils.py          # Clustering and feature-reshaping utilities
├── depthsplat/           # DepthSplat + ZPressor / ZPressor++ (Explicit 3DGS, 256x448)
├── mvsplat/              # MVSplat + ZPressor / ZPressor++ (Explicit 3DGS, 256x256)
├── pixelsplat/           # pixelSplat + ZPressor / ZPressor++ (Explicit 3DGS, 256x256)
├── lagernvs/             # LagerNVS + ZPressor++ (Frozen Latent NVS, 256x256)
├── lvsm/                 # LVSM Decoder-Only + ZPressor++ (Frozen Latent NVS, 256x256)
├── clift/                # CLiFT + ZPressor++ (Frozen Latent NVS, 256x448)
└── tests/                # NumPy math verification, PyTorch unit tests & backbone smoke tests
```

## Installation

### 1. Explicit 3DGS Environment (`DepthSplat`, `MVSplat`, `pixelSplat`)

Since `pixelSplat`, `MVSplat`, and `DepthSplat` share largely consistent dependencies, one environment runs all three explicit 3DGS codebases simultaneously:

```bash
conda create -n zpressor python=3.10 -y
conda activate zpressor
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 xformers==0.0.28.post3 \
  --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt

# Install ZPressor++ and ZPressor packages
pip install -e .
pip install -e ./zpressor
```

### 2. Frozen Latent NVS Environments (`LagerNVS`, `LVSM`, `CLiFT`)

Each latent NVS backbone provides its upstream `requirements.txt` inside `lagernvs/`, `lvsm/`, and `clift/`. After creating the backbone environment, install `zpressor_pp` from the repository root:

```bash
pip install -e .
```

### 3. Verify Installation

```bash
# Zero-dependency NumPy verification of spectral-entropy sizing & spherical RBF kernel
python3 tests/verify_math_numpy.py

# Full PyTorch unit tests, zero-init invariance, gradient checks & backbone smoke tests
pytest -v tests/test_zpressor_pp_torch.py tests/test_backbone_integration_smoke.py
```

## Model Zoo

Pre-trained models are hosted on [Hugging Face (`lhmd/ZPressor`)](https://huggingface.co/lhmd/ZPressor). Please place downloaded checkpoints under `./<backbone>/pretrained/`.

### ZPressor++ (Single-Checkpoint Elastic, Pose-Free)

All **ZPressor++** checkpoints are inference-only (optimizer and scheduler states stripped).

| Model | Codebase | Paradigm | Resolution | Size | Training Dataset | Download |
| :--- | :--- | :--- | :---: | :---: | :--- | :---: |
| `depthsplat-dl3dv-zpressor-pp-256x448.ckpt` | DepthSplat + ZPressor++ | Explicit 3DGS | $256 \times 448$ | 474 MiB | DL3DV-10K | [download](https://huggingface.co/lhmd/ZPressor/resolve/main/depthsplat-dl3dv-zpressor-pp-256x448.ckpt) |
| `mvsplat-re10k-zpressor-pp-256x256.ckpt` | MVSplat + ZPressor++ | Explicit 3DGS | $256 \times 256$ | 59 MiB | RealEstate10K | [download](https://huggingface.co/lhmd/ZPressor/resolve/main/mvsplat-re10k-zpressor-pp-256x256.ckpt) |
| `pixelsplat-re10k-zpressor-pp-256x256.ckpt` | pixelSplat + ZPressor++ | Explicit 3DGS | $256 \times 256$ | 467 MiB | RealEstate10K | [download](https://huggingface.co/lhmd/ZPressor/resolve/main/pixelsplat-re10k-zpressor-pp-256x256.ckpt) |
| `clift-dl3dv-zpressor-pp-256x448.pt` | CLiFT + ZPressor++ | Frozen Latent NVS | $256 \times 448$ | 347 MiB | DL3DV-10K | [download](https://huggingface.co/lhmd/ZPressor/resolve/main/clift-dl3dv-zpressor-pp-256x448.pt) |
| `lagernvs-dl3dv-zpressor-pp-256x256.pt` | LagerNVS + ZPressor++ | Frozen Latent NVS | $256 \times 256$ | 347 MiB | DL3DV-10K | [download](https://huggingface.co/lhmd/ZPressor/resolve/main/lagernvs-dl3dv-zpressor-pp-256x256.pt) |
| `lvsm-re10k-zpressor-pp-256x256.pt` | LVSM + ZPressor++ | Frozen Latent NVS | $256 \times 256$ | 347 MiB | RealEstate10K | [download](https://huggingface.co/lhmd/ZPressor/resolve/main/lvsm-re10k-zpressor-pp-256x256.pt) |

Quick download via `wget`:

```bash
# Explicit 3DGS
wget -P depthsplat/pretrained https://huggingface.co/lhmd/ZPressor/resolve/main/depthsplat-dl3dv-zpressor-pp-256x448.ckpt
wget -P mvsplat/pretrained https://huggingface.co/lhmd/ZPressor/resolve/main/mvsplat-re10k-zpressor-pp-256x256.ckpt
wget -P pixelsplat/pretrained https://huggingface.co/lhmd/ZPressor/resolve/main/pixelsplat-re10k-zpressor-pp-256x256.ckpt

# Frozen Latent NVS
wget -P clift/pretrained https://huggingface.co/lhmd/ZPressor/resolve/main/clift-dl3dv-zpressor-pp-256x448.pt
wget -P lagernvs/pretrained https://huggingface.co/lhmd/ZPressor/resolve/main/lagernvs-dl3dv-zpressor-pp-256x256.pt
wget -P lvsm/pretrained https://huggingface.co/lhmd/ZPressor/resolve/main/lvsm-re10k-zpressor-pp-256x256.pt
```

### ZPressor (NeurIPS 2025)

| Model | Codebase | Training Dataset | Download |
| :--- | :--- | :--- | :---: |
| `depthsplat-dl3dv-baseline-n50-256x448` | DepthSplat | RealEstate10K+DL3DV | [download](https://huggingface.co/lhmd/ZPressor/resolve/main/depthsplat-dl3dv-baseline-n50-256x448.ckpt) |
| `depthsplat-dl3dv-zpressor-n50-256x448` | DepthSplat + ZPressor | RealEstate10K+DL3DV | [download](https://huggingface.co/lhmd/ZPressor/resolve/main/depthsplat-dl3dv-zpressor-n50-256x448.ckpt) |
| `mvsplat-re10k-baseline-n200-256x256` | MVSplat | RealEstate10K | [download](https://huggingface.co/lhmd/ZPressor/resolve/main/mvsplat-re10k-baseline-n200-256x256.ckpt) |
| `mvsplat-re10k-zpressor-n200-256x256` | MVSplat + ZPressor | RealEstate10K | [download](https://huggingface.co/lhmd/ZPressor/resolve/main/mvsplat-re10k-zpressor-n200-256x256.ckpt) |
| `pixelsplat-re10k-baseline-n200-256x256` | pixelSplat | RealEstate10K | [download](https://huggingface.co/lhmd/ZPressor/resolve/main/pixelsplat-re10k-baseline-n200-256x256.ckpt) |
| `pixelsplat-re10k-zpressor-n200-256x256` | pixelSplat + ZPressor | RealEstate10K | [download](https://huggingface.co/lhmd/ZPressor/resolve/main/pixelsplat-re10k-zpressor-n200-256x256.ckpt) |

## Datasets

### DL3DV-10K

First, download the `DL3DV-10K` dataset following [the official script](https://github.com/DL3DV-10K/Dataset/blob/main/scripts/download.py), and optionally verify integrity with [count.sh](https://github.com/DL3DV-10K/Dataset/blob/main/scripts/count.sh). Then preprocess inside `depthsplat/`:

```bash
cd depthsplat
python src/scripts/convert_dl3dv_test.py --input_dir [ori_benchmark_path] --output_dir [benchmark_path]
python generate_dl3dv_index.py --dataset_path [benchmark_path] --bench --stage test
# You may modify the path of test stage index.json in convert_dl3dv_train.py
python src/scripts/convert_dl3dv_train.py \
    --input_base_dir [ori_dataset_path] \
    --output_base_dir [dataset_path] \
    --start_k 1 --end_k 11 --img_subdir images_8
python src/scripts/generate_dl3dv_index.py \
    --dataset_path [dataset_path] --start_k 1 --end_k 11
```

### RealEstate10K & ACID

Please refer to [pixelSplat](https://github.com/dcharatan/pixelsplat?tab=readme-ov-file#acquiring-datasets) for acquiring preprocessed versions, or download our preprocessed `.torch` splits directly from HuggingFace:
- **RealEstate10K**: [lhmd/re10k_torch](https://huggingface.co/datasets/lhmd/re10k_torch)
- **ACID**: [lhmd/acid_torch](https://huggingface.co/datasets/lhmd/acid_torch)

Expected dataset directory layout (symlink `./datasets` into each backbone folder as needed):

```text
datasets/
├── re10k/{train,test}/{000000.torch, ..., index.json}
├── acid/{test}/{000000.torch, ..., index.json}
└── dl3dv/{train,test}/{000000.torch, ..., index.json}
```

## Running the Code

Detailed codebase-specific instructions are provided in each folder ([DepthSplat](./depthsplat/README.md) / [MVSplat](./mvsplat/README.md) / [pixelSplat](./pixelsplat/README.md) / [LagerNVS](./lagernvs/README.md) / [LVSM](./lvsm/README.md) / [CLiFT](./clift/README.md)).

### ZPressor++ (Pose-Free, Single-Checkpoint Elastic)

```bash
# Explicit 3DGS
cd depthsplat && bash scripts/train_zpressor_pp.sh && bash scripts/eval_zpressor_pp.sh
cd ../mvsplat && bash scripts/train.sh && bash scripts/eval_zpressor_pp.sh
cd ../pixelsplat && bash scripts/train.sh && bash scripts/eval_zpressor_pp.sh

# Frozen Latent NVS
cd ../lagernvs && bash scripts/train_zpressor_pp.sh
cd ../lvsm && bash scripts/train_zpressor_pp.sh
cd ../clift && bash scripts/train_zpressor_pp.sh
```

```python
import torch
from zpressor_pp import ZPressorPPCompressor, ZPressorPPConfig

compressor = ZPressorPPCompressor(ZPressorPPConfig(dim=128, num_blocks=8, n_min=4, top_m_cap=12)).cuda().eval()
x = torch.randn(1, 36, 1024, 128, device="cuda")  # [B, V, P, C], pose-free
out = compressor(x, grid_shape=(32, 32), budget_cap=10)
# out.z: [B, A*, P, C], out.anchor_idx: [B, A*], out.n_used: A*
```

### ZPressor (NeurIPS 2025)

```bash
# DepthSplat + ZPressor (DL3DV-10K)
cd depthsplat && bash train.sh && python test.py

# MVSplat + ZPressor (RealEstate10K / ACID)
cd ../mvsplat && python test_re10k.py && python test_acid.py

# pixelSplat + ZPressor (RealEstate10K)
cd ../pixelsplat && python test_re10k.py
```

```python
import torch
from zpressor import ZPressor

zpressor = ZPressor(embed_dim=128, num_heads=4, num_layers=4).cuda().eval()
x = torch.randn(1, 36, 128, 32, 32, device="cuda")  # [B, V, C, H, W]
extrinsics = torch.eye(4, device="cuda").view(1, 1, 4, 4).repeat(1, 36, 1, 1)
z, centroids = zpressor(x, extrinsics=extrinsics, cluster_num=6)
```

## Citation

If you find **ZPressor++** or **ZPressor** useful for your research, please consider citing our papers:

```bibtex
@article{wang2026zpressorpp,
  title   = {ZPressor++: Adaptive Bottleneck-Aware Compression for Scalable Feed-Forward NVS},
  author  = {Wang, Weijie and Chen, Donny Y. and Zhang, Zeyu and Shi, Duochao and Liu, Akide and Wu, Biao and Cai, Jianfei and Zhuang, Bohan},
  journal = {arXiv preprint arXiv:2612.38455},
  year    = {2026}
}

@inproceedings{wang2025zpressor,
  title     = {ZPressor: Bottleneck-Aware Compression for Scalable Feed-Forward 3DGS},
  author    = {Wang, Weijie and Chen, Donny Y. and Zhang, Zeyu and Shi, Duochao and Liu, Akide and Zhuang, Bohan},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {38},
  pages     = {113407--113436},
  year      = {2025},
  publisher = {Curran Associates, Inc.},
  doi       = {10.52202/085713-3782}
}
```

## Contact

If you have any questions, please open an issue on this repository or contact Weijie Wang at `wangweijie@zju.edu.cn`.

## Acknowledgements

This project builds upon six open-source feed-forward NVS codebases: [pixelSplat](https://github.com/dcharatan/pixelsplat), [MVSplat](https://github.com/donydchen/mvsplat), [DepthSplat](https://github.com/cvg/depthsplat), [CLiFT](https://github.com/wang-yushen/CLiFT), [LagerNVS](https://github.com/facebookresearch/lagernvs), and [LVSM](https://github.com/haian-jin/LVSM). We thank all original authors for their excellent work.

D. Y. Chen's contributions were made while he was affiliated with Monash University.
