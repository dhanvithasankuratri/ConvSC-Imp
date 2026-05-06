"""
train.py - Training Script for ConvSC
======================================
This script:
  1. Loads the CIFAR-10 dataset
  2. Creates the ConvSC model
  3. Trains it end-to-end using MSE loss
  4. Trains over variable SNR (1–13 dB) so the model learns to handle
     different noise levels — this is a key aspect of the ConvSC paper.
  5. Saves the trained model weights to 'convsc_model.pth'

How to run:
    python train.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import random
import os
from model import ConvSC


# ─────────────────────────────────────────────────────────────
# CONFIGURATION — change these to adjust training
# ─────────────────────────────────────────────────────────────
CONFIG = {
    'batch_size'      : 128,       # images per training step
    'epochs'          : 15,        # total training epochs (increase for better results)
    'learning_rate'   : 1e-3,      # Adam optimizer learning rate
    'feature_channels': 16,        # compression bottleneck (fewer = more compressed)
    'channel_type'    : 'awgn',    # 'awgn' or 'rayleigh'
    'snr_range'       : (1, 13),   # SNR range in dB for variable-SNR training
    'save_path'       : 'convsc_model.pth',
    'data_dir'        : './data',
}


def get_dataloader(batch_size, data_dir):
    """
    Load CIFAR-10 dataset.
    CIFAR-10: 60,000 colour images (32x32), 10 classes.
    We normalize to [0, 1] using ToTensor().
    """
    transform = transforms.Compose([
        transforms.ToTensor(),          # converts PIL image [0,255] → tensor [0.0, 1.0]
    ])

    # Training set (50,000 images)
    train_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform
    )

    # Test set (10,000 images)
    test_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=transform
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,  num_workers=0)
    test_loader  = DataLoader(test_set,  batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"  Training samples : {len(train_set)}")
    print(f"  Test samples     : {len(test_set)}")
    return train_loader, test_loader


def train_one_epoch(model, loader, optimizer, criterion, snr_range, device):
    """
    Train the model for one full epoch.

    KEY IDEA — Variable SNR Training:
      For each mini-batch, we randomly pick an SNR from the training range.
      This forces the model to learn robust features that work across
      all noise levels, not just one fixed SNR.
    """
    model.train()
    total_loss = 0.0

    for batch_idx, (images, _) in enumerate(loader):
        # Move images to device (CPU in our case)
        images = images.to(device)

        # Randomly sample an SNR for this batch (variable SNR training)
        snr_db = random.uniform(snr_range[0], snr_range[1])

        # Forward pass: encode → channel → decode
        reconstructed, _ = model(images, snr_db=snr_db)

        # Loss: MSE between original and reconstructed image
        # (pixel-level reconstruction quality)
        loss = criterion(reconstructed, images)

        # Backward pass: compute gradients and update weights
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        # Print progress every 100 batches
        if (batch_idx + 1) % 100 == 0:
            avg = total_loss / (batch_idx + 1)
            print(f"    Batch [{batch_idx+1}/{len(loader)}]  Loss: {avg:.5f}  SNR: {snr_db:.1f} dB")

    return total_loss / len(loader)


def evaluate(model, loader, criterion, snr_db, device):
    """
    Evaluate model performance at a specific SNR.
    Returns average MSE loss over the test set.
    """
    model.eval()
    total_loss = 0.0

    with torch.no_grad():  # no gradients needed during evaluation
        for images, _ in loader:
            images = images.to(device)
            reconstructed, _ = model(images, snr_db=snr_db)
            loss = criterion(reconstructed, images)
            total_loss += loss.item()

    return total_loss / len(loader)


def main():
    print("=" * 55)
    print("  ConvSC — Semantic Communication System Training")
    print("=" * 55)

    # Use CPU (no GPU dependency as per requirements)
    device = torch.device('cpu')
    print(f"\n  Device : {device}")
    print(f"  Channel: {CONFIG['channel_type'].upper()}")
    print(f"  SNR range: {CONFIG['snr_range'][0]}–{CONFIG['snr_range'][1]} dB\n")

    # ── Load Data ────────────────────────────────────────────
    print("Loading CIFAR-10 dataset...")
    train_loader, test_loader = get_dataloader(CONFIG['batch_size'], CONFIG['data_dir'])

    # ── Build Model ──────────────────────────────────────────
    model = ConvSC(
        feature_channels=CONFIG['feature_channels'],
        channel_type=CONFIG['channel_type']
    ).to(device)

    # Count model parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel parameters: {total_params:,}")

    # ── Loss and Optimizer ───────────────────────────────────
    # MSE Loss: penalises pixel-level differences between original and reconstructed images
    criterion = nn.MSELoss()

    # Adam optimizer: adaptive learning rate, works well for deep networks
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['learning_rate'])

    # Learning rate scheduler: reduce LR when loss plateaus
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    # ── Training Loop ────────────────────────────────────────
    print("\n" + "─" * 55)
    print("Starting Training...")
    print("─" * 55)

    best_loss = float('inf')
    history = {'train_loss': [], 'test_loss': []}

    for epoch in range(1, CONFIG['epochs'] + 1):
        print(f"\nEpoch [{epoch}/{CONFIG['epochs']}]")

        # Train for one epoch (variable SNR)
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion,
            CONFIG['snr_range'], device
        )

        # Evaluate at a mid-range SNR (7 dB) to track progress
        test_loss = evaluate(model, test_loader, criterion, snr_db=7, device=device)

        # Update learning rate based on test loss
        scheduler.step(test_loss)

        # Record history
        history['train_loss'].append(train_loss)
        history['test_loss'].append(test_loss)

        print(f"  → Train Loss: {train_loss:.5f}  |  Test Loss @ 7dB: {test_loss:.5f}")

        # Save best model
        if test_loss < best_loss:
            best_loss = test_loss
            torch.save(model.state_dict(), CONFIG['save_path'])
            print(f"  ✓ Best model saved to '{CONFIG['save_path']}'")

    # ── Final Evaluation at Multiple SNRs ────────────────────
    print("\n" + "─" * 55)
    print("Final Evaluation across SNR levels:")
    print("─" * 55)

    # Load best saved model
    model.load_state_dict(torch.load(CONFIG['save_path'], map_location=device))
    model.eval()

    snr_values = [1, 3, 5, 7, 10, 13]
    print(f"\n{'SNR (dB)':<12} {'MSE Loss':<12}")
    print("-" * 25)
    for snr in snr_values:
        loss = evaluate(model, test_loader, criterion, snr_db=snr, device=device)
        print(f"{snr:<12} {loss:.5f}")

    print("\nTraining complete!")
    print(f"Best model saved to: {CONFIG['save_path']}")

    return history


if __name__ == '__main__':
    main()
