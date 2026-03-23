'''
CNN Model for the Raven Matrix Autoencoder
'''

import torch
import torch.nn as nn
import numpy as np

from constants import A1, A2, A3, B1, B2, B3, C1, C2


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(8, 2, kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        x = torch.sigmoid(self.conv1(x))
        x = torch.sigmoid(self.conv2(x))
        return x


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.deconv1 = nn.ConvTranspose2d(2, 8, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.deconv2 = nn.ConvTranspose2d(8, 1, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        x = torch.sigmoid(self.deconv1(x))
        x = torch.sigmoid(self.deconv2(x))
        return x


class Regressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(4, 10, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(10, 2, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        x = torch.sigmoid(self.conv1(x))
        x = torch.sigmoid(self.conv2(x))
        return x


class Model(nn.Module):
    '''
    Raven Matrix CNN Autoencoder
    '''

    def __init__(self, device='cpu'):
        super().__init__()
        self.device = device
        self.encoder = Encoder()
        self.decoder = Decoder()
        self.regressor = Regressor()
        self.to(device)

        self.opt_autoenc = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.decoder.parameters()))
        self.opt_regress = torch.optim.Adam(self.parameters())

    def autoencode(self, x):
        return self.decoder(self.encoder(x))

    def regress(self, x):
        '''
        Gets regression outputs.
        x: [16, 1, 64, 64] tensor of all images
        Returns: [6, 1, 64, 64] predicted images (A3, B3, C3_horiz, C1, C2, C3_vert)
        '''
        x_1 = x[[A1, B1, C1, A1, A2, A3]]
        x_2 = x[[A2, B2, C2, B1, B2, B3]]

        z_1 = self.encoder(x_1)
        z_2 = self.encoder(x_2)

        z_c = torch.cat([z_1, z_2], dim=1)  # [6, 4, 32, 32]

        z_pred = self.regressor(z_c)
        return self.decoder(z_pred)

    def fit(self, input_data, steps):
        '''
        Joint training: autoencoder + regressor
        '''
        x = self._prepare_input(input_data)
        for _ in range(steps):
            # Autoencoder step
            self.opt_autoenc.zero_grad()
            ae_loss = torch.mean((self.autoencode(x) - x) ** 2)
            ae_loss.backward()
            self.opt_autoenc.step()

            # Regressor step
            self.opt_regress.zero_grad()
            regression = self.regress(x)
            regress_result = regression[[0, 1, 3, 4]]
            expected = x[[A3, B3, C1, C2]]
            r_loss = torch.mean((regress_result - expected) ** 2)
            r_loss.backward()
            self.opt_regress.step()

    def fit_autoencoder(self, input_data, steps):
        '''
        Only fit the autoencoder
        '''
        x = self._prepare_input(input_data)
        for _ in range(steps):
            self.opt_autoenc.zero_grad()
            loss = torch.mean((self.autoencode(x) - x) ** 2)
            loss.backward()
            self.opt_autoenc.step()

    def save_summaries(self, input_data, epoch, writer=None):
        '''
        Computes PSNR distances and optionally logs to TensorBoard
        '''
        x = self._prepare_input(input_data)
        with torch.no_grad():
            regression = self.regress(x)
            ae_out = self.autoencode(x)

            ae_loss = torch.mean((ae_out - x) ** 2).item()

            regress_result = regression[[0, 1, 3, 4]]
            expected = x[[A3, B3, C1, C2]]
            r_loss = torch.mean((regress_result - expected) ** 2).item()

        if writer is not None:
            writer.add_scalar('autoencode_loss', ae_loss, epoch)
            writer.add_scalar('regress_loss', r_loss, epoch)
            for i in range(16):
                writer.add_image(f'autoencoded/img_{i}', ae_out[i], epoch)
            labels = ['A3', 'B3', 'C3_horizontal', 'C1', 'C2', 'C3_vertical']
            for i, label in enumerate(labels):
                writer.add_image(f'regressed/{label}', regression[i], epoch)

        return self._calculate_distances(
            x.cpu().numpy(), regression.cpu().numpy())

    def _calculate_distances(self, actual, regression):
        distances = np.zeros(8)
        for i in range(8):
            mse = np.mean(np.square(
                actual[i + 8] - (regression[2] + regression[5]) / 2))
            psnr = -10 * np.log10(mse)
            distances[i] = psnr
        return distances

    def _prepare_input(self, input_data):
        # input_data: [16, 64, 64] -> [16, 1, 64, 64] tensor
        x = input_data.reshape(16, 1, 64, 64)
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32)
        return x.to(self.device)
