import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np

# --- CONFIGURATION ---
CSV_PATH = "datasets/radar/complex.csv"  # Path to the downloaded Kaggle dataset
SEQ_LEN = 256             # From dataset description (Pulses per scenario)
N_ANTENNAS = 29           # From dataset description
BATCH_SIZE = 32
D_MODEL = 64
N_LAYERS = 4
LEARNING_RATE = 1e-3

# --- COMPLEX LAYERS & MAMBA BLOCK ---
class ComplexLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc_r = nn.Linear(in_features, out_features)
        self.fc_i = nn.Linear(in_features, out_features)

    def forward(self, x):
        r, i = x.real, x.imag
        out_r = self.fc_r(r) - self.fc_i(i)
        out_i = self.fc_r(i) + self.fc_i(r)
        return torch.complex(out_r, out_i)

class ComplexMamba3Block(nn.Module):
    def __init__(self, d_model, expand=2):
        super().__init__()
        self.d_inner = d_model * expand

        self.in_proj = ComplexLinear(d_model, self.d_inner * 2)
        self.out_proj = ComplexLinear(self.d_inner, d_model)

        # Independent convolution per complex component
        self.conv1d_r = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=4, groups=self.d_inner, padding=3)
        self.conv1d_i = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=4, groups=self.d_inner, padding=3)

        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        # x: (B, L, D)
        B, L, D = x.shape
        x_proj = self.in_proj(x) # (B, L, 2*D_inner)
        x_r, x_i = x_proj.real, x_proj.imag

        # Conv (Trapezoidal Approx)
        x_r = self.conv1d_r(x_r.transpose(1, 2)).transpose(1, 2)[..., :L]
        x_i = self.conv1d_i(x_i.transpose(1, 2)).transpose(1, 2)[..., :L]

        # SSM Scan (Simplified Complex Recurrence)
        # h_t = h_{t-1} + x_t  (Cumulative Sum approx for demo)
        # Real Mamba-3 uses selective scan kernels here
        scan_r = torch.cumsum(x_r, dim=1)
        scan_i = torch.cumsum(x_i, dim=1)

        # Gating
        z = torch.sigmoid(scan_r)
        out_r, out_i = scan_r * z, scan_i * z

        out = torch.complex(out_r, out_i)
        return self.out_proj(out[:, :, :self.d_inner])

class Mamba3RadarModel(nn.Module):
    def __init__(self, n_antennas, d_model=64, n_layers=4):
        super().__init__()
        # Input: 29 Antennas (Complex) -> Latent Dim
        self.encoder = ComplexLinear(n_antennas, d_model)

        self.layers = nn.ModuleList([
            ComplexMamba3Block(d_model) for _ in range(n_layers)
        ])

        # Output: Latent Dim -> 29 Antennas
        self.decoder = ComplexLinear(d_model, n_antennas)

    def forward(self, x):
        # x: (Batch, Seq_Len, n_antennas)
        x_emb = self.encoder(x)

        for layer in self.layers:
            x_emb = layer(x_emb) + x_emb # Residual

        return self.decoder(x_emb)
