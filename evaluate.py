import torch
import torch.nn as nn
import json
import os
import argparse
from model import ResNet18
from data import load_cifar10
from sklearn.metrics import confusion_matrix
import numpy as np

def evaluate_model(model, test_loader, criterion, device, checkpoint_path):
    """
    Evaluate the model on the test set.

    Args:
        model: The neural network model
        test_loader: DataLoader for test data
        criterion: Loss function
        device: Device to evaluate on (cpu/cuda)
        checkpoint_path: Path to the model checkpoint

    Returns:
        dict: Dictionary containing test loss, accuracy, and confusion matrix
    """
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    test_loss = 0.0
    test_correct = 0
    test_total = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            test_loss += loss.item()
            _, predicted = outputs.max(1)
            test_total += targets.size(0)
            test_correct += predicted.eq(targets).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    test_loss = test_loss / len(test_loader)
    test_acc = 100. * test_correct / test_total
    conf_matrix = confusion_matrix(all_targets, all_preds)

    return {
        'test_loss': test_loss,
        'test_acc': test_acc,
        'confusion_matrix': conf_matrix.tolist(),
        'all_preds': all_preds,
        'all_targets': all_targets
    }

def main():
    parser = argparse.ArgumentParser(description='Evaluate ResNet18 on CIFAR-10')
    parser.add_argument('--checkpoint', type=str, default='best_model.pth',
                        help='Checkpoint to evaluate (default: best_model.pth)')
    args = parser.parse_args()

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Load data
    print('Loading CIFAR-10 dataset...')
    _, _, test_loader, _, _, test_data = load_cifar10()
    print(f'Test samples: {len(test_data)}')

    # Initialize model
    print('Initializing ResNet18 model...')
    model = ResNet18()

    # Define loss function
    criterion = nn.CrossEntropyLoss()

    # Determine checkpoint path
    checkpoint_dir = './cifar10-project/checkpoints'
    checkpoint_path = os.path.join(checkpoint_dir, args.checkpoint)

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')

    print(f'Evaluating model from checkpoint: {checkpoint_path}')

    # Evaluate
    results = evaluate_model(model, test_loader, criterion, device, checkpoint_path)

    # Print results
    print(f'\nTest Results:')
    print(f'Test Loss: {results["test_loss"]:.4f}')
    print(f'Test Accuracy: {results["test_acc"]:.2f}%')
    print(f'Confusion Matrix:\n{np.array(results["confusion_matrix"])}')

    # Save results
    results_dir = './cifar10-project/results'
    os.makedirs(results_dir, exist_ok=True)

    # Save as JSON
    results_json = {
        'test_loss': results['test_loss'],
        'test_acc': results['test_acc'],
        'confusion_matrix': results['confusion_matrix']
    }
    json_path = os.path.join(results_dir, 'evaluation_results.json')
    with open(json_path, 'w') as f:
        json.dump(results_json, f, indent=4)
    print(f'Results saved to JSON: {json_path}')

    # Also save as CSV for easy viewing
    csv_path = os.path.join(results_dir, 'evaluation_results.csv')
    with open(csv_path, 'w') as f:
        f.write('metric,value\n')
        f.write(f'test_loss,{results["test_loss"]}\n')
        f.write(f'test_acc,{results["test_acc"]}\n')
    print(f'Results saved to CSV: {csv_path}')

if __name__ == '__main__':
    main()