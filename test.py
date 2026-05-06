"""
test.py - Testing & Visualization for ConvSC
=============================================
This script:
  1. Loads the trained model
  2. Runs inference at multiple SNR values
  3. Plots original vs reconstructed images side by side
  4. Plots MSE loss vs SNR curve (shows degradation at low SNR)
  5. Saves all plots to the 'results/' folder

How to run:
    python test.py
    (Run train.py first to generate 'convsc_model.pth')
"""

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')       # non-interactive backend (works without display)
import matplotlib.pyplot as plt
import numpy as np
import os
from model import ConvSC


# ─────────────────────────────────────────────────────────────
# CONFIGURATION — must match what was used in train.py
# ─────────────────────────────────────────────────────────────
CONFIG = {
    'batch_size'      : 64,
    'feature_channels': 16,
    'channel_type'    : 'awgn',
    'model_path'      : 'convsc_model.pth',
    'data_dir'        : './data',
    'results_dir'     : 'results',
    'num_show'        : 6,         # number of images to show in comparison grid
}

CIFAR10_CLASSES = ['airplane','automobile','bird','cat','deer',
                   'dog','frog','horse','ship','truck']


def load_test_data(batch_size, data_dir):
    """Load CIFAR-10 test set."""
    transform = transforms.Compose([transforms.ToTensor()])
    test_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=transform
    )
    loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=0)
    return loader, test_set


def tensor_to_numpy(tensor):
    """Convert a (C, H, W) tensor in [0,1] to a (H, W, C) numpy array."""
    return tensor.permute(1, 2, 0).numpy()


def plot_comparison(originals, reconstructions_dict, labels, save_path):
    """
    Plot a grid: rows = SNR values, columns = image samples.
    Each row shows original on top, reconstructed below.

    Args:
        originals           : list of (C,H,W) tensors (original images)
        reconstructions_dict: {snr_db: list of (C,H,W) tensors}
        labels              : class name for each image
        save_path           : where to save the plot
    """
    snr_values = sorted(reconstructions_dict.keys())
    n_images   = len(originals)
    n_rows     = 1 + len(snr_values)   # 1 row for originals + 1 row per SNR
    n_cols     = n_images

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.5 * n_cols, 2.5 * n_rows))
    fig.suptitle("ConvSC — Original vs Reconstructed Images\n(each row = different SNR)",
                 fontsize=14, fontweight='bold', y=1.01)

    # Row 0: Original images
    for col, (img, lbl) in enumerate(zip(originals, labels)):
        ax = axes[0, col]
        ax.imshow(tensor_to_numpy(img))
        ax.set_title(lbl, fontsize=9)
        ax.axis('off')
        if col == 0:
            ax.set_ylabel("Original", fontsize=10, fontweight='bold', rotation=90)

    # Rows 1+: Reconstructed at each SNR
    for row_idx, snr in enumerate(snr_values):
        for col, img in enumerate(reconstructions_dict[snr]):
            ax = axes[row_idx + 1, col]
            ax.imshow(tensor_to_numpy(img.clamp(0, 1)))
            ax.axis('off')
        axes[row_idx + 1, 0].set_ylabel(f"SNR={snr}dB", fontsize=10,
                                         fontweight='bold', rotation=90)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_snr_vs_loss(snr_values, mse_values, psnr_values, channel_type, save_path):
    """
    Plot two curves:
      (a) MSE Loss vs SNR — shows reconstruction error drops as SNR increases
      (b) PSNR vs SNR    — peak signal-to-noise ratio (higher = better quality)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"ConvSC Performance vs SNR  [{channel_type.upper()} Channel]",
                 fontsize=13, fontweight='bold')

    # ── MSE plot ──────────────────────────────────────────────
    ax1.plot(snr_values, mse_values, 'o-', color='steelblue', linewidth=2,
             markersize=7, label='MSE Loss')
    ax1.fill_between(snr_values, mse_values, alpha=0.15, color='steelblue')
    ax1.set_xlabel("SNR (dB)", fontsize=11)
    ax1.set_ylabel("MSE Loss", fontsize=11)
    ax1.set_title("Reconstruction Error vs SNR", fontsize=11)
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend(fontsize=10)
    # Annotation: lower SNR = worse reconstruction
    ax1.annotate("← More noise\n   worse quality",
                 xy=(snr_values[0], mse_values[0]),
                 xytext=(snr_values[2], mse_values[0]),
                 fontsize=8, color='gray',
                 arrowprops=dict(arrowstyle='->', color='gray'))

    # ── PSNR plot ─────────────────────────────────────────────
    ax2.plot(snr_values, psnr_values, 's-', color='tomato', linewidth=2,
             markersize=7, label='PSNR (dB)')
    ax2.fill_between(snr_values, psnr_values, alpha=0.15, color='tomato')
    ax2.set_xlabel("SNR (dB)", fontsize=11)
    ax2.set_ylabel("PSNR (dB)", fontsize=11)
    ax2.set_title("PSNR vs SNR", fontsize=11)
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def mse_to_psnr(mse, max_val=1.0):
    """Convert MSE to PSNR (Peak Signal-to-Noise Ratio) in dB."""
    if mse == 0:
        return float('inf')
    return 10 * np.log10((max_val ** 2) / mse)


def main():
    os.makedirs(CONFIG['results_dir'], exist_ok=True)
    device = torch.device('cpu')

    print("=" * 55)
    print("  ConvSC — Testing & Visualization")
    print("=" * 55)

    # ── Load Data ────────────────────────────────────────────
    print("\nLoading CIFAR-10 test set...")
    test_loader, test_set = load_test_data(CONFIG['batch_size'], CONFIG['data_dir'])

    # ── Load Model ───────────────────────────────────────────
    model = ConvSC(
        feature_channels=CONFIG['feature_channels'],
        channel_type=CONFIG['channel_type']
    ).to(device)

    if not os.path.exists(CONFIG['model_path']):
        print(f"\nERROR: Model file '{CONFIG['model_path']}' not found.")
        print("Please run `python train.py` first to train the model.\n")
        return

    model.load_state_dict(torch.load(CONFIG['model_path'], map_location=device))
    model.eval()
    print(f"Loaded model from '{CONFIG['model_path']}'")

    # ── Grab a sample batch ──────────────────────────────────
    sample_images, sample_labels = next(iter(test_loader))
    sample_images = sample_images[:CONFIG['num_show']]
    sample_labels = [CIFAR10_CLASSES[l] for l in sample_labels[:CONFIG['num_show']]]

    # ── Visualize at multiple SNRs ────────────────────────────
    snr_eval_list = [1, 3, 7, 13]
    reconstructions_dict = {}

    print("\nRunning inference at SNR values:", snr_eval_list)
    with torch.no_grad():
        for snr in snr_eval_list:
            recon, _ = model(sample_images, snr_db=snr)
            reconstructions_dict[snr] = [recon[i].cpu() for i in range(CONFIG['num_show'])]
            print(f"  SNR {snr:2d} dB  → done")

    print("\nSaving image comparison plot...")
    plot_comparison(
        originals=[sample_images[i].cpu() for i in range(CONFIG['num_show'])],
        reconstructions_dict=reconstructions_dict,
        labels=sample_labels,
        save_path=os.path.join(CONFIG['results_dir'], 'comparison.png')
    )

    # ── SNR vs Loss curve ────────────────────────────────────
    print("\nComputing MSE and PSNR across SNR range...")
    criterion  = nn.MSELoss()
    snr_range  = [1, 3, 5, 7, 9, 11, 13]
    mse_values = []
    psnr_values= []

    with torch.no_grad():
        for snr in snr_range:
            total_loss = 0.0
            count = 0
            for images, _ in test_loader:
                images = images.to(device)
                recon, _ = model(images, snr_db=snr)
                total_loss += criterion(recon, images).item()
                count += 1
            avg_mse = total_loss / count
            mse_values.append(avg_mse)
            psnr_values.append(mse_to_psnr(avg_mse))
            print(f"  SNR {snr:2d} dB  MSE={avg_mse:.5f}  PSNR={psnr_values[-1]:.2f} dB")

    print("\nSaving SNR vs Loss plot...")
    plot_snr_vs_loss(
        snr_range, mse_values, psnr_values,
        channel_type=CONFIG['channel_type'],
        save_path=os.path.join(CONFIG['results_dir'], 'snr_vs_loss.png')
    )

    print(f"\n✓ All results saved to '{CONFIG['results_dir']}/' folder.")
    print("  - comparison.png  : original vs reconstructed images at various SNRs")
    print("  - snr_vs_loss.png : MSE and PSNR curves vs SNR")


if __name__ == '__main__':
    main()
