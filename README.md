# MNIST GAN (TensorFlow 2.x / Keras)

This project implements and trains a simple **Generative Adversarial Network (GAN)** using **TensorFlow 2.x (Keras API)** to generate handwritten digit images resembling the **MNIST** dataset.

## Project structure
- `GenAI.ipynb` - End-to-end notebook (data loading, preprocessing, model definitions, training loop, sample image grids, and loss curve plotting).
- `GAN_Report.pdf` - Short report (2-3 pages) including architecture summary, results, and observations.

## Requirements
- Python 3.9+
- TensorFlow 2.x
- NumPy
- Matplotlib

Install dependencies (example):
```bash
pip install tensorflow numpy matplotlib
```

## How to run
1. Open the notebook:
   ```bash
   jupyter notebook GenAI.ipynb
   ```
2. Run all cells from top to bottom.

The notebook will:
- Load MNIST and normalize images to **[-1, 1]**
- Build the generator and discriminator
- Train the GAN for **20 epochs**
- Display a **4x4** grid of generated samples every few epochs
- Plot generator vs discriminator loss curves

## Key training configuration
- Latent (noise) vector: `100`
- Batch size: `256`
- Epochs: `20`
- Loss: Binary Cross-Entropy (BCE)
- Optimizer: Adam (`learning_rate=0.0002`, `beta_1=0.5`)

## Model overview
**Generator** (noise → 28x28 image)
- Dense (7x7x256) → BatchNorm → LeakyReLU
- Reshape (7, 7, 256)
- Conv2DTranspose 128 (stride 1) → BatchNorm → LeakyReLU
- Conv2DTranspose 64 (stride 2) → BatchNorm → LeakyReLU
- Conv2DTranspose 1 (stride 2) → **Tanh**

**Discriminator** (image → probability real/fake)
- Conv2D 64 (stride 2) → LeakyReLU → Dropout
- Conv2D 128 (stride 2) → LeakyReLU → Dropout
- Flatten → Dense 1 (Sigmoid)

