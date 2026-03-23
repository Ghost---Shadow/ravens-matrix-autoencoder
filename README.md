# Zero-shot Raven's Progressive Matrix Solver

Solving [Raven's Progressive Matrices](https://en.wikipedia.org/wiki/Raven%27s_Progressive_Matrices) using a CNN autoencoder + regressor, without any prior training data. Each puzzle is solved independently through a two-phase training process.

## How it works

1. **Autoencoder pre-training** (first 5000 epochs): learns to encode/decode the 16 images in each puzzle
2. **Joint training** (next 5000 epochs): trains a regressor to predict missing matrix cells using encoded representations
3. **Answer selection**: compares predicted C3 against all 8 options using PSNR; highest PSNR = selected answer

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Package image data (only needed once)
python package_data.py

# Train and evaluate
python train.py
```

Results are saved to `./output/` including PSNR plots and predicted images per sample.

## Architecture

- **Encoder**: Conv2D(1→8, stride=1) → Conv2D(8→2, stride=2) with sigmoid activations
- **Decoder**: ConvTranspose2d mirror of encoder
- **Regressor**: Takes concatenated encodings of row/column pairs, predicts missing cell

Built with PyTorch.

## Results

### Predicted output
![](./imgs/1000_CNN_CNN.png)

### Expected
![](./data/sample0/a3.png)
![](./data/sample0/b3.png)
![](./data/sample0/o8.png)

### PSNR
![](./imgs/PSNR.png)

The diagram shows the PSNR between the available options and the predicted output. The correct answer has the highest PSNR.
