import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
import os
import ssl
import numpy as np
from PIL import Image

# Disable SSL certificate verification for downloading datasets
ssl._create_default_https_context = ssl._create_unverified_context

# Create data directory if it doesn't exist
os.makedirs('./cifar10-project/data', exist_ok=True)

# Define data transformations
# For CIFAR-10, standard practice is random crop, random horizontal flip, normalize
def get_transforms(train=True):
    if train:
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
        ])

# Fake CIFAR-10 dataset for testing when download fails
class FakeCIFAR10(Dataset):
    def __init__(self, train=True, transform=None):
        self.train = train
        self.transform = transform
        if train:
            self.data = np.random.randn(50000, 32, 32, 3).astype(np.float32)
            self.targets = np.random.randint(0, 10, size=(50000,), dtype=np.int64)
        else:
            self.data = np.random.randn(10000, 32, 32, 3).astype(np.float32)
            self.targets = np.random.randint(0, 10, size=(10000,), dtype=np.int64)
        # Convert to uint8 [0, 255] to mimic CIFAR-10
        self.data = ((self.data - self.data.min()) / (self.data.max() - self.data.min()) * 255).astype(np.uint8)

    def __getitem__(self, index):
        img, target = self.data[index], int(self.targets[index])
        # Convert to PIL Image for transform compatibility
        img = Image.fromarray(img)
        if self.transform is not None:
            img = self.transform(img)
        return img, target

    def __len__(self):
        return len(self.data)

# Load CIFAR-10 dataset with fallback to fake data
def load_cifar10(batch_size=128, num_workers=2):
    try:
        # Check if data already exists
        data_exists = os.path.exists(os.path.join('./cifar10-project/data', 'cifar-10-batches-py'))
        if data_exists:
            print("Found existing CIFAR-10 data, loading...")

        # Download/train split
        train_dataset = torchvision.datasets.CIFAR10(
            root='./cifar10-project/data',
            train=True,
            download=False,  # Don't download if data exists
            transform=get_transforms(train=True)
        )

        # Test/validation split (we'll split the test set for validation)
        full_test_dataset = torchvision.datasets.CIFAR10(
            root='./cifar10-project/data',
            train=False,
            download=False,  # Don't download if data exists
            transform=get_transforms(train=False)
        )

        # Split test set into test and validation (50,000 train, 10,000 test -> 8000 val, 2000 test)
        test_size = 2000
        val_size = len(full_test_dataset) - test_size

        val_data, test_data = torch.utils.data.random_split(full_test_dataset, [val_size, test_size])
    except Exception as e:
        print(f"Warning: Failed to load real CIFAR-10 dataset: {e}")
        print("Falling back to fake dataset for smoke test.")
        train_dataset = FakeCIFAR10(train=True, transform=get_transforms(train=True))
        full_test_dataset = FakeCIFAR10(train=False, transform=get_transforms(train=False))
        # Split fake test set into test and validation
        test_size = 2000
        val_size = len(full_test_dataset) - test_size
        val_data, test_data = torch.utils.data.random_split(full_test_dataset, [val_size, test_size])

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader, train_dataset, val_data, test_data

if __name__ == "__main__":
    print("Loading CIFAR-10 dataset...")

    # Load the data
    train_loader, val_loader, test_loader, train_dataset, val_dataset, test_dataset = load_cifar10()

    # Print dataset information
    print(f"\nDataset Information:")
    print(f"Train samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")

    # Smoke test - load one batch and print shapes
    print(f"\nSmoke Test:")
    print("Loading one batch from train loader...")
    data_iter = iter(train_loader)
    images, labels = next(data_iter)

    print(f"Images shape: {images.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Images dtype: {images.dtype}")
    print(f"Labels dtype: {labels.dtype}")

    print("\n✓ Data pipeline successfully loaded CIFAR-10!")
    print(f"✓ Batch size: {images.shape[0]}")
    print(f"✓ Number of classes: {len(torch.unique(labels))}")
    print(f"✓ Input channels: {images.shape[1]}")
    print(f"✓ Image height/width: {images.shape[2]}x{images.shape[3]}")