# SE-MambaUNet for Cuffless Blood Pressure Monitoring

This repository contains the implementation of SE-MambaUNet for continuous blood pressure monitoring using PPG signals.

## Project Structure

```
SE-MambaUNet_BP/
├── data/                   # Data storage
│   ├── raw/                # Raw MIMIC/UCI data (mat or csv)
│   └── processed/          # Processed .npy files
├── models/                 # Model definitions
│   ├── __init__.py
│   ├── modules.py          # Base blocks (SE-ResBlock, ResidualPath)
│   ├── mamba_layer.py      # Mamba module
│   └── se_mamba_unet.py    # Main SE-MambaUNet model
├── utils/                  # Utility functions
│   ├── preprocess.py       # Signal processing
│   ├── metrics.py          # Evaluation metrics
│   └── post_process.py     # Peak detection
├── config.py               # Configuration
├── dataset.py              # Data loading
├── losses.py               # Loss functions
├── train.py                # Training script
└── evaluate.py            # Evaluation script
```

## Setup

1. Create a conda environment:
```bash
conda create -n bp_monitor python=3.9
conda activate bp_monitor
```

2. Install dependencies:
```bash
pip install torch torchvision torchaudio
pip install mamba-ssm
pip install numpy pandas scipy scikit-learn matplotlib
```

## Usage

1. Preprocess data:
```bash
python utils/preprocess.py
```

2. Train the model:
```bash
python train.py
```

3. Evaluate the model:
```bash
python evaluate.py
```
