import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import argparse
import os
import csv
import time
from model import ResNet18
from data import load_cifar10

def train(model, train_loader, val_loader, criterion, optimizer, scheduler, device, epochs, dry_run=False):
    """
    Train the model and validate after each epoch.

    Args:
        model: The neural network model
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        criterion: Loss function
        optimizer: Optimizer for training
        scheduler: Learning rate scheduler
        device: Device to train on (cpu/cuda)
        epochs: Number of epochs to train
        dry_run: If True, run only 1 batch for fast testing
    """
    # Create logs directory if it doesn't exist
    log_dir = './cifar10-project/logs'
    os.makedirs(log_dir, exist_ok=True)

    # Create checkpoints directory if it doesn't exist
    checkpoint_dir = './cifar10-project/checkpoints'
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Create log file with headers if it doesn't exist
    log_file = os.path.join(log_dir, 'train_log.csv')
    if not os.path.exists(log_file):
        with open(log_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['epoch', 'train_loss', 'train_acc', 'val_loss', 'val_acc', 'lr'])

    best_val_acc = 0.0

    for epoch in range(epochs):
        start_time = time.time()

        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)

            # Zero the parameter gradients
            optimizer.zero_grad()

            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            # Backward pass and optimize
            loss.backward()
            optimizer.step()

            # Statistics
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += targets.size(0)
            train_correct += predicted.eq(targets).sum().item()

            # If dry_run, only run 1 batch
            if dry_run:
                break

        train_loss = train_loss / (batch_idx + 1)
        train_acc = 100. * train_correct / train_total

        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for batch_idx, (inputs, targets) in enumerate(val_loader):
                inputs, targets = inputs.to(device), targets.to(device)

                outputs = model(inputs)
                loss = criterion(outputs, targets)

                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += targets.size(0)
                val_correct += predicted.eq(targets).sum().item()

                # If dry_run, only run 1 batch
                if dry_run:
                    break

        val_loss = val_loss / (batch_idx + 1)
        val_acc = 100. * val_correct / val_total

        # Update learning rate
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        # Calculate epoch time
        epoch_time = time.time() - start_time

        # Log to CSV
        with open(log_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch + 1, train_loss, train_acc, val_loss, val_acc, current_lr])

        # Print progress
        print(f'Epoch [{epoch+1}/{epochs}] '
              f'Time: {epoch_time:.2f}s '
              f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% '
              f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}% '
              f'LR: {current_lr:.6f}')

        # Save checkpoint
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'train_acc': train_acc,
            'val_acc': val_acc,
        }

        # Save latest checkpoint
        torch.save(checkpoint, os.path.join(checkpoint_dir, 'latest_checkpoint.pth'))

        # Save best model based on validation accuracy
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(checkpoint, os.path.join(checkpoint_dir, 'best_model.pth'))
            print(f'  ** New best model saved with Val Acc: {val_acc:.2f}% **')

        # If dry_run, break after first epoch
        if dry_run:
            print("Dry run completed. Exiting.")
            break

def main():
    parser = argparse.ArgumentParser(description='Train ResNet18 on CIFAR-10')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs to train (default: 10)')
    parser.add_argument('--dry-run', action='store_true', help='Run only 1 batch for fast testing')
    args = parser.parse_args()

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Load data
    print('Loading CIFAR-10 dataset...')
    train_loader, val_loader, test_loader, train_dataset, val_data, test_data = load_cifar10()
    print(f'Train samples: {len(train_dataset)}')
    print(f'Validation samples: {len(val_data)}')
    print(f'Test samples: {len(test_data)}')

    # Initialize model
    print('Initializing ResNet18 model...')
    model = ResNet18()
    model = model.to(device)

    # Define loss function
    criterion = nn.CrossEntropyLoss()

    # Define optimizer (SGD with momentum)
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)

    # Define scheduler (CosineAnnealingLR)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    print(f'Starting training for {args.epochs} epochs...')
    if args.dry_run:
        print('DRY RUN MODE: Will run only 1 batch per epoch')

    # Train the model
    train(model, train_loader, val_loader, criterion, optimizer, scheduler, device, args.epochs, args.dry_run)

    print('Training completed!')
    print(f'Best model saved to: ./cifar10-project/checkpoints/best_model.pth')
    print(f'Training log saved to: ./cifar10-project/logs/train_log.csv')

if __name__ == '__main__':
    main()