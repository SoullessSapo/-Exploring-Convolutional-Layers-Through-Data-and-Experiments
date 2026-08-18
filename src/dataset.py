"""Dataset exploration, loading and transformation pipeline for CIFAR-10."""

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]

# Normalization constants calculated from CIFAR-10 dataset
NORM_MEAN = [0.4914, 0.4822, 0.4465]
NORM_STD = [0.2023, 0.1994, 0.2010]


def get_transforms():
    """Returns training and validation transforms."""
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORM_MEAN, std=NORM_STD)
    ])
    
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=NORM_MEAN, std=NORM_STD)
    ])
    
    return train_transform, val_transform


def get_dataloaders(data_dir='./data', batch_size=64, num_workers=2):
    """Downloads CIFAR-10 and returns train and validation DataLoader instances."""
    train_tf, val_tf = get_transforms()
    
    train_dataset = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_tf)
    val_dataset = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=val_tf)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    return train_loader, val_loader, train_dataset, val_dataset


def visualize_eda(dataset, num_per_class=3, save_path=None):
    """Plots a grid of sample images across all 10 classes."""
    fig, axes = plt.subplots(len(CLASSES), num_per_class, figsize=(num_per_class * 2, len(CLASSES) * 1.5))
    class_counts = {i: 0 for i in range(len(CLASSES))}
    samples = {i: [] for i in range(len(CLASSES))}
    
    # Raw un-normalized dataset for visualization
    raw_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transforms.ToTensor())
    
    for img, label in raw_dataset:
        if class_counts[label] < num_per_class:
            samples[label].append(img)
            class_counts[label] += 1
        if all(count == num_per_class for count in class_counts.values()):
            break
            
    for label_idx, label_name in enumerate(CLASSES):
        for sample_idx in range(num_per_class):
            ax = axes[label_idx, sample_idx]
            img = samples[label_idx][sample_idx].permute(1, 2, 0).numpy()
            ax.imshow(img)
            ax.axis('off')
            if sample_idx == 0:
                ax.set_title(label_name, fontsize=10, loc='left', fontweight='bold')
                
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.show()
