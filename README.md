# ConvSC — Semantic Communication System for Wireless Image Transmission
### A Simplified PyTorch Implementation for Students

---

## 📁 Project Structure

```
convsc/
│
├── model.py         ← All neural network modules (encoder, decoder, channel, attention)
├── train.py         ← Full training loop with variable SNR
├── test.py          ← Evaluation & visualization (after training)
├── demo.py          ← Quick end-to-end demo (3 epochs, fast)
├── requirements.txt ← Python dependencies
└── results/         ← Output images are saved here (auto-created)
```

---

## 🚀 How to Run

### Step 1 — Install dependencies
```bash
pip install torch torchvision matplotlib numpy
```

### Step 2A — Quick demo (3 epochs, fast)
```bash
python demo.py
```

### Step 2B — Full training (15 epochs, better quality)
```bash
python train.py
python test.py
```

### Outputs
After running, check the `results/` folder:
- `demo_comparison.png` — original vs reconstructed images at different SNRs
- `demo_snr_curve.png` — MSE and PSNR vs SNR plots
- `comparison.png` (after test.py) — full comparison grid
- `snr_vs_loss.png` (after test.py) — performance curves

---

## 🧠 How This Relates to the ConvSC Paper

### The Problem
Traditional wireless image transmission uses two separate steps:
1. **Source coding** (e.g., JPEG) — compress the image
2. **Channel coding** (e.g., turbo codes) — protect against noise

These steps are designed independently, which is **suboptimal** — especially at low SNR.

### The ConvSC Idea
Instead of two separate steps, train a **single deep neural network end-to-end**:

```
Image → [Encoder] → [Channel] → [Decoder] → Reconstructed Image
                         ↑
                   (adds noise, simulates wireless)
```

The encoder learns to extract only the **semantically important features** of the image
(edges, shapes, colours) and the decoder learns to reconstruct from noisy versions of those.
Because training includes the channel model, the entire system adapts to noise automatically.

### Key Concept: Semantic Features
Instead of transmitting pixel values (32×32×3 = 3,072 numbers), the encoder
transmits a compressed feature map (16×16×16 = 4,096 values in this implementation).
The features capture *meaning* rather than raw pixels, making reconstruction more robust.

---

## 🔧 Module-by-Module Explanation

### 1. SemanticEncoder (`model.py`)
```
Input  : (Batch, 3, 32, 32)   ← RGB CIFAR-10 image
Output : (Batch, 16, 16, 16)  ← compressed semantic features
```
- **3 convolutional layers** with BatchNorm + ReLU
- Second layer uses `stride=2` to downsample 32→16 (spatial compression)
- Learns to keep only the information needed for reconstruction

### 2. SemanticAttention (`model.py`)
```
Input  : (B, 16, 16, 16)  ← feature map
Output : (B, 16, 16, 16)  ← recalibrated feature map (same shape)
```
- **Channel attention** — assigns an importance weight (0–1) to each of the 16 feature channels
- Uses Global Average Pooling → 2-layer MLP → Sigmoid
- Equivalent to: "pay more attention to the features that matter most"
- Simplified version of the Semantic Adaptive Module (SAM) from the paper

### 3. AWGNChannel (`model.py`)
```
y = x + noise,   noise ~ N(0, σ²)
σ² = signal_power / SNR_linear
SNR_linear = 10^(SNR_dB / 10)
```
- Models the most basic wireless channel
- Higher SNR → less noise → better reconstruction
- Used during **training** so the whole system learns noise robustness

### 4. RayleighChannel (`model.py`)
```
y = h·x + noise
h ~ Rayleigh distribution (|complex Gaussian| / √2)
```
- Models **multipath fading** (signal bounces off walls/objects)
- More realistic and harder than AWGN
- Enable by setting `channel_type='rayleigh'` in config

### 5. SemanticDecoder (`model.py`)
```
Input  : (B, 16, 16, 16)  ← noisy received features
Output : (B, 3, 32, 32)   ← reconstructed image
```
- Mirror of encoder — **upsamples** features back to image size
- Uses `ConvTranspose2d` to go 16→32 (reverse of stride=2 encoder)
- Final `Sigmoid` ensures pixel values stay in [0, 1]

---

## 📊 Training Strategy: Variable SNR

The paper trains across a **range of SNR values** (1–13 dB), not just one fixed value.

**Why?** So the model learns to:
- Compress aggressively when the channel is good (high SNR)
- Preserve the most critical features when the channel is bad (low SNR)

In code (train.py):
```python
snr_db = random.uniform(1, 13)   # different SNR for each mini-batch
reconstructed, _ = model(images, snr_db=snr_db)
loss = criterion(reconstructed, images)  # MSE loss
```

---

## 📈 Expected Results

After full training (15 epochs):

| SNR (dB) | Expected MSE | Expected PSNR |
|----------|-------------|---------------|
| 1        | ~0.030      | ~15 dB        |
| 5        | ~0.015      | ~18 dB        |
| 10       | ~0.008      | ~21 dB        |
| 13       | ~0.006      | ~22 dB        |

Images at 1 dB will be noticeably blurry/noisy.
Images at 13 dB will be much closer to originals.

---

## 🎓 Viva Questions & Answers

**Q: What is a semantic communication system?**
A: A system that transmits the *meaning* or *content* of data rather than raw bits.
   The encoder extracts semantic features; the decoder reconstructs from them.

**Q: Why use an end-to-end neural network instead of JPEG + turbo codes?**
A: Traditional systems optimize source and channel coding independently.
   End-to-end training jointly optimizes both for the actual channel, which is
   provably better, especially at low SNR (the "cliff effect" in digital comms).

**Q: What does the attention module do?**
A: It assigns learned importance weights to each feature channel.
   Features that are most useful for reconstruction get higher weights,
   so they dominate the transmitted signal — especially important at low SNR.

**Q: Why MSE loss?**
A: MSE (Mean Squared Error) directly penalizes pixel-level differences.
   It's equivalent to maximizing PSNR, which is the standard image quality metric.
   The paper uses MSE; more advanced variants use perceptual loss (VGG features).

**Q: What is AWGN vs Rayleigh fading?**
A: AWGN adds pure random Gaussian noise — models thermal noise in electronics.
   Rayleigh fading additionally multiplies the signal by a random gain h,
   modeling multipath propagation (signal bouncing off objects in the environment).

**Q: How does SNR affect reconstruction quality?**
A: Lower SNR → more noise added → features corrupted → blurrier reconstruction.
   Higher SNR → cleaner signal → features preserved → sharper reconstruction.
   This is shown in the comparison images and the MSE vs SNR curve.

---

## 🔑 Key Hyperparameters to Know

| Parameter         | Value | Meaning |
|-------------------|-------|---------|
| `feature_channels`| 16    | Compression ratio; fewer = more compressed |
| `batch_size`      | 128   | Images per gradient update |
| `learning_rate`   | 1e-3  | Step size for Adam optimizer |
| `epochs`          | 15    | Full passes over training data |
| `snr_range`       | 1–13 dB | Range of noise levels during training |
