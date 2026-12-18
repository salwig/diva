# DiVA

[![License: AFL-3.0](https://img.shields.io/badge/License-AFL--3.0-yellow.svg)](LICENSE)

**DiVA** combines recent Vision Transformer (ViT) foundation models with an ensemble of distribution- and graph-based semi-supervised learning (GSSL) for highly efficient learning and strong semi-supervised classification performance for few labels.

To get started, follow the [installation instructions](#installation) and explore the provided [example](#run-the-demo).

## Installation

### Requirements

Ensure the following requirements are met for installation:

- A C++ compiler that supports the C++17 Standard, such as the [GNU g++ Compiler](https://gcc.gnu.org/)
- [Python 3](https://www.python.org/) (version 3.9 or higher)
- [OpenMP](https://www.openmp.org/) (for parallel execution)

**Note:** The code has only been tested on Linux distributions.

### Setup

To complete the setup:

1. [Clone the Repository](#clone-the-repository).
1. [Install the Python packages](#install-python-packages).
1. (Optionally) [download the DINOv3 weights](#dino-backbones).
1. (Optionally) [obtain the datasets](#datasets).

#### Clone the Repository

Clone this repository with the `--recursive` flag to include the required submodules:

```bash
git clone --recursive https://github.com/salwig/diva.git
cd diva/
```

**Note:** if you have cloned the repository without the `--recursive` flag, run the following command inside the repository to initialize and update the submodules manually:

```bash
git submodule update --init --recursive
```

This will download further requirements: [VAMM](https://github.com/variational-sublinear-clustering/vamm.git) and [EMMI](https://github.com/variational-sublinear-clustering/emmi.git), for mixture model optimization, together with their dependencies.

#### Install Python Packages

We recommend using [Anaconda](https://www.anaconda.com/) to and create a new environment:

```bash
conda create -n diva "python>=3.9,<3.15"
conda activate diva
```

Next, install DiVA and its dependencies with [pip](https://pypi.org/project/pip/):

```bash
pip install .
```

#### DINO Backbones

DiVA supports both DINOv2 and DINOv3 backbones.
DINOv2 weights are automatically downloaded the first time a model is used.
For the DINOv3 backbones, you need to manually download the DINOv3 weights as described in the official [DINOv3 GitHub](https://github.com/facebookresearch/dinov3) repository.
Place the downloaded weights in `./diva/extern/weights/`.

##### List of supported DINO-Backbones

###### DINOv2

- `"dinov2_vits14"`
- `"dinov2_vitb14"`
- `"dinov2_vitl14"`
- `"dinov2_vitg14"`

###### DINOv3

- `"dinov3_vits16"`
- `"dinov3_vits16plus"`
- `"dinov3_vitb16"`
- `"dinov3_vitl16"`
- `"dinov3_vith16plus"`
- `"dinov3_vit7b16"`
- `"dinov3_convnext_tiny"`
- `"dinov3_convnext_small"`
- `"dinov3_convnext_base"`
- `"dinov3_convnext_large"`

#### Datasets

The demo supports the following datasets:

- CIFAR-10
- CIFAR-100
- Clean STL-10
- ImageNet-1k

CIFAR-10 and CIFAR-100 will be automatically downloaded the first time you use them.

To obtain the clean STL-10 dataset, please follow the steps at the [SemiOccam GitHub](https://github.com/Shu1L0n9/SemiOccam#-clean-stl-10-dataset--how-to-load) to log in to Hugging Face. Once the login is successful, the dataset will be downloaded automatically the first time you use it.

To obtain the ImageNet-1k dataset, you need to download it manually by following the instructions provided on [image-net.org](https://www.image-net.org/).

## Run the Demo

After completing the [installation](#installation), you will be able to run **DiVA**.
In the provided [demo](./examples/demo.py), you can configure:

- `dataset`: the dataset to use (`"cifar10"`, `"cifar100"`, `"stl10"`, or `"imagenet"`)
- `C`: the number of components
- `Nl`: the number of labeled training examples
- `backbone`: DINO backbone to use

The demo fits DiVA to a selected dataset and reports the top-1 and top-5 error rates for both the train-set and test-set.

Run the demo using

```bash
conda activate diva
cd examples
python3 demo.py
```

## Related Publications

If you use this work, please cite the following paper:
**TODO:** update reference

S. Salwig, T. Kahlke and J. Lücke.
"A Single Label is All You Need: Density-based Label Propagation on Vision Transformer Embeddings".
*[arXiv](https://arxiv.org/)* (2026).

```bibtex
@article{SalwigEtAl2026,
  author  = {Sebastian Salwig and Till Kahlke and J{{\"o}}rg L{{\"u}}cke},
  title   = {A Single Label is All You Need: Density-based Label Propagation on Vision Transformer Embeddings},
  journal = {arXiv},
  year    = {2026},
  url     = {https://arxiv.org/}
}
```
