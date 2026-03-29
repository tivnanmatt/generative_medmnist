# Generative MedMNIST

This project explores generative modeling for MedMNIST datasets.

## Setup Instructions

Due to connectivity issues with `anaconda.com` and `conda.anaconda.org` in some environments, we recommend the following installation methods.

### Prerequisites

- [Miniforge](https://github.com/conda-forge/miniforge) (Recommended over Miniconda)
- NVIDIA GPU with CUDA 12.9+ drivers

### 1. Recommended: Virtual Environment with Pip

This method is most reliable if Conda channels are timing out.

```bash
# Create a virtual environment using Miniforge's Python
/home/local/PARTNERS/mt1178/miniforge/bin/python3.13 -m venv ~/gen_medmnist_env
source ~/gen_medmnist_env/bin/activate

# Install PyTorch with CUDA 12.8 support
python -m pip install --upgrade pip
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# Install Project Dependencies
python -m pip install medmnist fire pandas scikit-learn scikit-image tqdm

# Clone EDM Dependency
git clone https://github.com/NVlabs/edm.git
```

### 2. Using Conda (if available)

If you have connectivity to `conda-forge`:

```bash
# Create environment from yml
conda env create -f environment.yml
conda activate gen_medmnist

# Clone EDM Dependency
git clone https://github.com/NVlabs/edm.git
```

## Usage

Activate the environment before running scripts:
```bash
source ~/gen_medmnist_env/bin/activate
```
