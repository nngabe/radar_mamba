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

# --- DATASET HANDLER ---
class KaggleMimoDataset(Dataset):
    def __init__(self, csv_file, seq_len=256):
        print(f"Loading {csv_file}...")
        
        # 1. Load Data
        # The CSV has columns: angle, ant_1, ant_2, ..., ant_29
        # We assume headers exist. If raw dataset has no headers, adjust accordingly.
        df = pd.read_csv(csv_file)
        
        # 2. Filter Antenna Columns
        ant_cols = [c for c in df.columns if 'ant' in c.lower()]
        self.n_antennas = len(ant_cols)
        print(f"Found {self.n_antennas} antenna columns.")
        
        # 3. Convert String to Complex
        # Data format might be "(0.1+0.5j)" string. 
        # We apply a vectorized converter.
        print("Converting strings to complex numbers (this may take a moment)...")
        raw_data = df[ant_cols].values
        
        # Function to safe convert python complex string to complex64
        # Note: Python uses 'j', some datasets use 'i'. Adjust replace if needed.
        v_complex = np.vectorize(lambda x: complex(x.replace('i', 'j')) if isinstance(x, str) else x)
        self.data_complex = v_complex(raw_data).astype(np.complex64)
        
        # 4. Reshape into Scenarios
        # Total rows should be divisible by SEQ_LEN (256)
        n_samples = len(self.data_complex) // seq_len
        self.data_complex = self.data_complex[:n_samples * seq_len] # Truncate extras
        self.scenarios = self.data_complex.reshape(n_samples, seq_len, self.n_antennas)
        
        print(f"Dataset Loaded: {self.scenarios.shape} (Scenarios, Pulses, Antennas)")

    def __len__(self):
        return len(self.scenarios)

    def __getitem__(self, idx):
        # Data: (256, 29)
        scene = self.scenarios[idx]
        
        # Input: t=0 to t=254
        x = scene[:-1]
        # Target: t=1 to t=255 (Next Step Prediction)
        y = scene[1:]
        
        return torch.from_numpy(x), torch.from_numpy(y)

# --- MOCK DATA GENERATOR (For Testing without File) ---
class MockKaggleDataset(Dataset):
    def __init__(self, n_scenes=100, seq_len=256, n_ant=29):
        print("Using Mock Data (Real CSV not found)...")
        # Simulate rotating phasors (Doppler shift) across antennas
        self.data = []
        for _ in range(n_scenes):
            t = np.linspace(0, 4*np.pi, seq_len).reshape(-1, 1)
            ant_idx = np.arange(n_ant).reshape(1, -1)
            # Signal = Time rotation + Spatial Phase shift
            sig = np.exp(1j * (t + 0.5 * ant_idx)) 
            noise = (np.random.randn(*sig.shape) + 1j * np.random.randn(*sig.shape)) * 0.1
            self.data.append((sig + noise).astype(np.complex64))
            
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        scene = self.data[idx]
        return torch.from_numpy(scene[:-1]), torch.from_numpy(scene[1:])

# Factory to choose Real or Mock
def get_dataset(path):
    import os
    if os.path.exists(path):
        return KaggleMimoDataset(path, SEQ_LEN)
    else:
        return MockKaggleDataset()
