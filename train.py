'''
Loads data and trains the neural network
'''

import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from model_cnn import Model

# Reproducibility
torch.manual_seed(42)

INPUT_FILE = './data/processed.npy'
X = np.load(INPUT_FILE)
X = X / 255.0

EPOCHS = 10000
STEP = 100
OUTPUT_DIR = './output'

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Using device: {device}')

os.makedirs(OUTPUT_DIR, exist_ok=True)


def plot(i, d_array):
    '''
    Plots the PSNR over training for each option
    '''
    plt.figure(i)
    d_array = np.stack(d_array)
    plt.plot(d_array)
    plt.title(f'Sample {i} - PSNR per Option')
    plt.xlabel('Epoch (x100)')
    plt.ylabel('PSNR (dB)')
    plt.legend(['Option %d' % (j + 1) for j in range(8)], loc='upper left')
    plt.savefig(os.path.join(OUTPUT_DIR, f'psnr_sample{i}.png'))


def save_predictions(model, sample, sample_idx):
    '''
    Saves the predicted C3 image and autoencoded images to disk
    '''
    x = model._prepare_input(sample)
    with torch.no_grad():
        regression = model.regress(x)
        predicted_c3 = ((regression[2] + regression[5]) / 2).squeeze().cpu().numpy()
        predicted_c3 = (predicted_c3 * 255).clip(0, 255).astype(np.uint8)

        import cv2
        cv2.imwrite(
            os.path.join(OUTPUT_DIR, f'sample{sample_idx}_predicted_c3.png'),
            predicted_c3)


INDICES = list(range(12))
results = {}

for index, sample in enumerate(X[INDICES]):
    model = Model(device=device)
    sample_id = INDICES[index]
    print(f'Training Sample {sample_id}')
    D_ARRAY = []
    for epoch in range(0, EPOCHS + 1, STEP):

        if epoch < EPOCHS / 2:
            model.fit_autoencoder(sample, STEP)
        else:
            model.fit(sample, STEP)

        if epoch % STEP == 0:
            if epoch % 1000 == 0:
                print(f'  epoch {epoch}')
            D_ARRAY.append(model.save_summaries(sample, epoch))

    # Select the answer: option with highest final PSNR
    final_psnr = D_ARRAY[-1]
    best_option = int(np.argmax(final_psnr)) + 1
    results[sample_id] = best_option
    print(f'  -> Selected answer: Option {best_option} (PSNR={final_psnr[best_option - 1]:.2f} dB)')

    plot(sample_id, D_ARRAY)
    save_predictions(model, sample, sample_id)

# Summary
print('\n=== Results ===')
for sid in sorted(results):
    print(f'Sample {sid}: Option {results[sid]}')

plt.show()
