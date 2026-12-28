# Explainable prostate cancer segmentation in MRI

## Setup (VS Code terminal)
    python -m venv .venv
    .venv\Scripts\activate            # Windows
    source .venv/bin/activate         # Linux / macOS
    # install PyTorch with CUDA using the command from https://pytorch.org/get-started/locally/
    pip install -r requirements.txt
    python scripts/check_setup.py

## Data
Download prostate158_train.zip (2.8 GB) from https://zenodo.org/record/6481141
and unzip it into data/raw/. Then run scripts/explore_data.py on one case.

## Folders
- configs/   settings
- src/       code (models now; data, training, metrics, XAI next)
- scripts/   runnable scripts
- data/      not tracked by git
- outputs/   checkpoints, figures, results
- docs/      notes and report
