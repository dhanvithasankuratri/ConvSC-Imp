"""
model.py - ConvSC: Semantic Communication System for Image Transmission
=======================================================================
This file defines all the neural network modules:
  1. SemanticEncoder   - Extracts meaningful features from an image
  2. SemanticDecoder   - Reconstructs image from received features
  3. SemanticAttention - Highlights the most important features (simplified SAM)
  4. AWGNChannel       - Adds Gaussian noise (simulates wireless noise)
  5. RayleighChannel   - Adds fading + noise (simulates real wireless channels)
  6. ConvSC            - Combines everything into one end-to-end system

Paper reference:
  "Deep Learning-Based Semantic Communication System for Wireless Image Transmission"
  The key idea: instead of sending raw pixel data, the encoder sends only the
  *semantically important* features. The decoder then reconstructs the image
  from these compressed features even after they pass through a noisy channel.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ─────────────────────────────────────────────────────────────
# 1. SEMANTIC ENCODER
#    Role: Compress the input image into a compact feature vector
#          that captures the "meaning" of the image.
#    Architecture: 3 convolutional layers with batch norm + ReLU
#    Input:  (B, 3, 32, 32)  ← CIFAR-10 image
#    Output: (B, C_out, H', W')  ← compressed feature map
# ─────────────────────────────────────────────────────────────
class SemanticEncoder(nn.Module):
    def __init__(self, in_channels=3, feature_channels=16):
        """
        Args:
            in_channels     : number of input image channels (3 for RGB)
            feature_channels: number of output feature channels (controls compression)
        """
        super(SemanticEncoder, self).__init__()

        self.encoder = nn.Sequential(
            # Layer 1: 3 → 32 channels, spatial size stays same (padding=1)
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            # Layer 2: downsample 32x32 → 16x16, channels 32 → 64
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            # Layer 3: produce final compressed features, 16x16, channels 64 → feature_channels
            nn.Conv2d(64, feature_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(feature_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.encoder(x)
        # Output shape: (B, feature_channels, 16, 16)


# ─────────────────────────────────────────────────────────────
# 2. SEMANTIC ATTENTION MODULE (Simplified SAM)
#    Role: Decide which features are MOST IMPORTANT before transmission.
#          In the paper, this is called the "Semantic Adaptive Module".
#    How it works: Channel attention — generates a weight per channel,
#                  then multiplies features by those weights.
#    Think of it like: "focus on what matters, ignore noise"
# ─────────────────────────────────────────────────────────────
class SemanticAttention(nn.Module):
    def __init__(self, channels, reduction=4):
        """
        Args:
            channels : number of feature channels to attend over
            reduction: bottleneck factor for the attention MLP
        """
        super(SemanticAttention, self).__init__()

        # Global average pooling squeezes spatial dims → scalar per channel
        self.gap = nn.AdaptiveAvgPool2d(1)

        # Small MLP to compute attention weights for each channel
        self.attention_mlp = nn.Sequential(
            nn.Linear(channels, channels // reduction),  # compress
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),  # expand back
            nn.Sigmoid()                                  # output in [0, 1]
        )

    def forward(self, x):
        # x shape: (B, C, H, W)
        B, C, H, W = x.shape

        # Step 1: Global average pool → (B, C, 1, 1) → (B, C)
        pooled = self.gap(x).view(B, C)

        # Step 2: MLP to get per-channel weights → (B, C)
        weights = self.attention_mlp(pooled)

        # Step 3: Reshape weights → (B, C, 1, 1) and multiply
        weights = weights.view(B, C, 1, 1)

        # Step 4: Recalibrate features (emphasise important channels)
        return x * weights


# ─────────────────────────────────────────────────────────────
# 3. AWGN CHANNEL (Additive White Gaussian Noise)
#    Role: Simulates the most basic wireless channel.
#    How it works: Adds random Gaussian noise scaled by SNR.
#    SNR (Signal-to-Noise Ratio) in dB: higher = cleaner signal.
#    Formula: y = x + noise,  noise ~ N(0, σ²)
#             σ² = signal_power / linear_SNR
# ─────────────────────────────────────────────────────────────
class AWGNChannel(nn.Module):
    def __init__(self):
        super(AWGNChannel, self).__init__()

    def forward(self, x, snr_db):
        """
        Args:
            x      : transmitted feature tensor  (B, C, H, W)
            snr_db : signal-to-noise ratio in dB (scalar)
        Returns:
            y      : noisy received tensor, same shape as x
        """
        if not self.training and snr_db is None:
            return x  # no noise during pure eval without SNR

        # Convert SNR from dB to linear scale
        snr_linear = 10 ** (snr_db / 10.0)

        # Compute average signal power per sample
        signal_power = x.pow(2).mean()

        # Compute required noise power
        noise_power = signal_power / snr_linear

        # Generate Gaussian noise with the same shape as x
        noise = torch.randn_like(x) * torch.sqrt(noise_power)

        return x + noise


# ─────────────────────────────────────────────────────────────
# 4. RAYLEIGH FADING CHANNEL
#    Role: Simulates a more realistic wireless channel where
#          the signal bounces off walls/objects (multipath).
#    How it works:
#      - Multiply signal by a random fading coefficient h
#      - h follows a Rayleigh distribution (magnitude of complex Gaussian)
#      - Then add AWGN noise on top
#    This is harder for the system to handle than pure AWGN.
# ─────────────────────────────────────────────────────────────
class RayleighChannel(nn.Module):
    def __init__(self):
        super(RayleighChannel, self).__init__()

    def forward(self, x, snr_db):
        """
        Args:
            x      : transmitted feature tensor  (B, C, H, W)
            snr_db : signal-to-noise ratio in dB
        Returns:
            y      : faded + noisy received tensor
        """
        # Convert SNR from dB to linear
        snr_linear = 10 ** (snr_db / 10.0)

        # Rayleigh fading: h = |h_real + j*h_imag| / sqrt(2)
        # We model just the magnitude for simplicity
        h_real = torch.randn(x.shape[0], 1, 1, 1, device=x.device)
        h_imag = torch.randn(x.shape[0], 1, 1, 1, device=x.device)
        h = torch.sqrt(h_real**2 + h_imag**2) / math.sqrt(2)

        # Apply fading to signal
        faded = x * h

        # Add AWGN noise
        signal_power = faded.pow(2).mean()
        noise_power = signal_power / snr_linear
        noise = torch.randn_like(faded) * torch.sqrt(noise_power)

        return faded + noise


# ─────────────────────────────────────────────────────────────
# 5. SEMANTIC DECODER
#    Role: Reconstruct the original image from received (noisy) features.
#    Architecture: Mirror of encoder — upsample back to 32x32
#    Input:  (B, feature_channels, 16, 16)
#    Output: (B, 3, 32, 32)  ← reconstructed image
# ─────────────────────────────────────────────────────────────
class SemanticDecoder(nn.Module):
    def __init__(self, feature_channels=16, out_channels=3):
        """
        Args:
            feature_channels: number of input feature channels (must match encoder output)
            out_channels    : number of output channels (3 for RGB)
        """
        super(SemanticDecoder, self).__init__()

        self.decoder = nn.Sequential(
            # Layer 1: expand channels, keep spatial size
            nn.Conv2d(feature_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            # Layer 2: upsample 16x16 → 32x32 (reverse of encoder stride=2)
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            # Layer 3: produce final RGB image
            nn.Conv2d(32, out_channels, kernel_size=3, padding=1),
            nn.Sigmoid()  # squash output to [0, 1] to match normalized image values
        )

    def forward(self, x):
        return self.decoder(x)
        # Output shape: (B, 3, 32, 32)


# ─────────────────────────────────────────────────────────────
# 6. FULL ConvSC SYSTEM (End-to-End)
#    This connects all modules:
#      Image → Encoder → Attention → Channel → Decoder → Reconstructed Image
#
#    This is the key contribution of the paper:
#    Instead of separate source and channel coding (like JPEG + turbo codes),
#    everything is trained JOINTLY end-to-end with a single loss function.
# ─────────────────────────────────────────────────────────────
class ConvSC(nn.Module):
    def __init__(self, feature_channels=16, channel_type='awgn'):
        """
        Args:
            feature_channels: compression bottleneck size
            channel_type    : 'awgn' or 'rayleigh'
        """
        super(ConvSC, self).__init__()

        self.encoder   = SemanticEncoder(in_channels=3, feature_channels=feature_channels)
        self.attention = SemanticAttention(channels=feature_channels)
        self.decoder   = SemanticDecoder(feature_channels=feature_channels, out_channels=3)

        # Select channel model
        if channel_type == 'rayleigh':
            self.channel = RayleighChannel()
        else:
            self.channel = AWGNChannel()

        self.channel_type = channel_type

    def forward(self, x, snr_db=10):
        """
        Full forward pass:
          x        : input image batch  (B, 3, 32, 32)
          snr_db   : channel noise level in dB

        Returns:
          x_hat    : reconstructed image (B, 3, 32, 32)
          features : encoded features before channel (for visualization)
        """
        # Step 1: Encode image into semantic features
        features = self.encoder(x)              # (B, C, 16, 16)

        # Step 2: Apply attention to focus on important features
        features = self.attention(features)     # (B, C, 16, 16)

        # Step 3: Pass through simulated wireless channel (adds noise)
        received = self.channel(features, snr_db)  # (B, C, 16, 16)

        # Step 4: Decode received (noisy) features back to image
        x_hat = self.decoder(received)          # (B, 3, 32, 32)

        return x_hat, features
