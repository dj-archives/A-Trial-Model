# CIFAR-10 Image Classification with ResNet18

This project implements a ResNet18 model for classifying images from the CIFAR-10 dataset using PyTorch. The pipeline includes data loading, training, and evaluation scripts.

## Project Structure

The project is organized as follows:

```
cifar10-project/
├── data.py                 # Script to load and prepare CIFAR-10 dataset
├── train.py                # Script to train the model
├── evaluate.py             # Script to evaluate the model
├── model.py                # Defines the ResNet18 architecture
├── README.md               # This file
├── cifar10-project/        # Directory containing data, logs, checkpoints, and results
│   ├── data/               # Stores CIFAR-10 dataset (downloaded automatically)
│   ├── logs/               # Training logs (CSV format)
│   ├── checkpoints/        # Model checkpoints (latest and best)
│   └── results/            # Evaluation results (JSON and CSV)
└── __pycache__/            # Python cache directory
```

## Installation

### Dependencies
The project requires the following Python packages:
- torch
- torchvision
- scikit-learn
- numpy
- Pillow

You can install them using pip:
```bash
pip install torch torchvision scikit-learn numpy pillow
```

## Usage

### 1. Data Preparation
The data loading is handled automatically by the training and evaluation scripts. The `data.py` script can be run independently to verify the data pipeline:
```bash
python data.py
```
This will download the CIFAR-10 dataset (if not already present) and load a batch to verify the pipeline.

### 2. Training
To train the model, run:
```bash
python train.py [--epochs EPOCHS] [--dry-run]
```
- `--epochs`: Number of epochs to train (default: 10)
- `--dry-run`: Run only 1 batch per epoch for fast testing (useful for verifying the pipeline)

Example:
```bash
# Train for 10 epochs (default)
python train.py

# Train for 50 epochs
python train.py --epochs 50

# Dry run (1 batch per epoch)
python train.py --dry-run
```

### 3. Evaluation
To evaluate a trained model, run:
```bash
python evaluate.py --checkpoint CHECKPOINT_FILE
```
- `--checkpoint`: Name of the checkpoint file in the `checkpoints` directory (default: `best_model.pth`)

Example:
```bash
# Evaluate the best model
python evaluate.py

# Evaluate a specific checkpoint
python evaluate.py --checkpoint latest_checkpoint.pth
```

## Current Status

The pipeline has been tested with a dry-run and executes without errors. Below is the output from a recent dry-run test:

```
Using device: cpu
Loading CIFAR-10 dataset...
Train samples: 50000
Validation samples: 8000
Test samples: 2000
Initializing ResNet18 model...
Starting training for 10 epochs...
DRY RUN MODE: Will run only 1 batch per epoch
Epoch [1/10] Time: 0.12s Train Loss: 1.8023, Train Acc: 33.59% Val Loss: 1.6923, Val Acc: 39.06% LR: 0.099000
  ** New best model saved with Val Acc: 39.06% **
Dry run completed. Exiting.
Training completed!
Best model saved to: ./cifar10-project/checkpoints/best_model.pth
Training log saved to: ./cifar10-project/logs/train_log.csv
```

Evaluation of the dry-run checkpoint:
```
Using device: cpu
Loading CIFAR-10 dataset...
Test samples: 2000
Initializing ResNet18 model...
Evaluating model from checkpoint: ./cifar10-project/checkpoints/best_model.pth

Test Results:
Test Loss: 1.6598
Test Accuracy: 40.50%
Confusion Matrix:
[[39 23 24 26 18 16 20 22 19 13]
 [18 39 17 22 20 19 19 17 16 13]
 [21 20 37 21 23 18 20 15 16 19]
 [19 20 20 38 18 17 18 19 19 12]
 [18 18 22 18 41 14 16 14 20 20]
 [15 20 17 19 12 41 16 18 18 24]
 [16 19 19 18 15 16 40 19 19 19]
 [17 18 15 19 20 19 18 40 16 18]
 [19 16 15 22 17 18 18 16 39 20]
 [15 19 18 17 18 24 21 16 19 31]]
Results saved to JSON: ./cifar10-project/results/evaluation_results.json
Results saved to CSV: ./cifar10-project/results/evaluation_results.csv
```

Note: The dry-run uses a small subset of data, so the accuracy is not representative of a full training run. For actual training, run without the `--dry-run` flag.

## License
This project is for educational purposes.