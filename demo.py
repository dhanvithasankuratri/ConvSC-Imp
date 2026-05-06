"""
demo.py - Quick Demo (trains 3 epochs, then visualizes)
=========================================================
Run this for a fast end-to-end test of the entire pipeline.
It trains for only 3 epochs so it finishes quickly — quality
will be lower than full training but the system will work.

How to run:
    python demo.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import random, os, numpy as np
from model import ConvSC

# ── Settings ──────────────────────────────────────────────────
EPOCHS           = 3           # small for quick demo
BATCH_SIZE       = 128
FEATURE_CHANNELS = 16
CHANNEL_TYPE     = 'awgn'      # change to 'rayleigh' to try fading channel
SNR_RANGE        = (1, 13)
DATA_DIR         = './data'
RESULTS_DIR      = 'results'
os.makedirs(RESULTS_DIR, exist_ok=True)

CIFAR10_CLASSES = ['airplane','automobile','bird','cat','deer',
                   'dog','frog','horse','ship','truck']

print("=" * 55)
print("  ConvSC — Quick Demo")
print(f"  Channel : {CHANNEL_TYPE.upper()}")
print(f"  Epochs  : {EPOCHS}  (increase in train.py for best results)")
print("=" * 55)

# ── Data ──────────────────────────────────────────────────────
transform = transforms.Compose([transforms.ToTensor()])
train_set = torchvision.datasets.CIFAR10(DATA_DIR, train=True,  download=True, transform=transform)
test_set  = torchvision.datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=transform)
train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
test_loader  = DataLoader(test_set,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
print(f"\nDataset loaded. Train: {len(train_set)}  Test: {len(test_set)}")

# ── Model ─────────────────────────────────────────────────────
device    = torch.device('cpu')
model     = ConvSC(feature_channels=FEATURE_CHANNELS, channel_type=CHANNEL_TYPE).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
print(f"Model built. Parameters: {sum(p.numel() for p in model.parameters()):,}")

# ── Training ──────────────────────────────────────────────────
print("\nTraining...")
for epoch in range(1, EPOCHS + 1):
    model.train()
    total = 0
    for i, (imgs, _) in enumerate(train_loader):
        snr = random.uniform(*SNR_RANGE)
        recon, _ = model(imgs, snr_db=snr)
        loss = criterion(recon, imgs)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        total += loss.item()
    print(f"  Epoch {epoch}/{EPOCHS}  Avg Loss: {total/len(train_loader):.5f}")

# ── Visualize ─────────────────────────────────────────────────
print("\nGenerating visualizations...")
model.eval()
sample_imgs, sample_lbls = next(iter(test_loader))
sample_imgs = sample_imgs[:8]
labels = [CIFAR10_CLASSES[l] for l in sample_lbls[:8]]

snr_show = [1, 7, 13]
fig, axes = plt.subplots(1 + len(snr_show), 8, figsize=(18, 2.8 * (1 + len(snr_show))))
fig.suptitle(f"ConvSC Demo  [{CHANNEL_TYPE.upper()} channel]  —  Original vs Reconstructed",
             fontsize=13, fontweight='bold')

with torch.no_grad():
    for col in range(8):
        ax = axes[0, col]
        ax.imshow(sample_imgs[col].permute(1,2,0).numpy())
        ax.set_title(labels[col], fontsize=8)
        ax.axis('off')
    axes[0, 0].set_ylabel("Original", fontsize=9, fontweight='bold')

    for row, snr in enumerate(snr_show):
        recon, _ = model(sample_imgs, snr_db=snr)
        for col in range(8):
            axes[row+1, col].imshow(recon[col].clamp(0,1).permute(1,2,0).numpy())
            axes[row+1, col].axis('off')
        axes[row+1, 0].set_ylabel(f"SNR={snr}dB", fontsize=9, fontweight='bold')

plt.tight_layout()
save_path = os.path.join(RESULTS_DIR, 'demo_comparison.png')
plt.savefig(save_path, dpi=120, bbox_inches='tight')
plt.close()
print(f"  Saved: {save_path}")

# ── SNR curve ─────────────────────────────────────────────────
snr_vals, mse_vals, psnr_vals = [], [], []
with torch.no_grad():
    for snr in [1, 3, 5, 7, 9, 11, 13]:
        total = 0
        for imgs, _ in test_loader:
            recon, _ = model(imgs, snr_db=snr)
            total += criterion(recon, imgs).item()
        mse = total / len(test_loader)
        psnr = 10 * np.log10(1.0 / mse) if mse > 0 else 100
        snr_vals.append(snr); mse_vals.append(mse); psnr_vals.append(psnr)
        print(f"  SNR {snr:2d} dB  MSE={mse:.5f}  PSNR={psnr:.2f} dB")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
fig.suptitle(f"ConvSC Performance  [{CHANNEL_TYPE.upper()}]", fontsize=12, fontweight='bold')
ax1.plot(snr_vals, mse_vals, 'o-', color='steelblue', lw=2); ax1.set_xlabel("SNR (dB)"); ax1.set_ylabel("MSE"); ax1.set_title("MSE vs SNR"); ax1.grid(alpha=0.4)
ax2.plot(snr_vals, psnr_vals, 's-', color='tomato', lw=2); ax2.set_xlabel("SNR (dB)"); ax2.set_ylabel("PSNR (dB)"); ax2.set_title("PSNR vs SNR"); ax2.grid(alpha=0.4)
plt.tight_layout()
curve_path = os.path.join(RESULTS_DIR, 'demo_snr_curve.png')
plt.savefig(curve_path, dpi=120, bbox_inches='tight')
plt.close()
print(f"  Saved: {curve_path}")

print(f"\n✓ Demo complete! Check the '{RESULTS_DIR}/' folder for output images.")
