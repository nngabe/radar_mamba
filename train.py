import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np

from data import get_dataset
from model import Mamba3RadarModel

# --- CONFIGURATION ---
CSV_PATH = "datasets/radar/complex.csv"  # Path to the downloaded Kaggle dataset
SEQ_LEN = 256             # From dataset description (Pulses per scenario)
N_ANTENNAS = 29           # From dataset description
BATCH_SIZE = 32
D_MODEL = 64
N_LAYERS = 4
LEARNING_RATE = 1e-3

# --- EXECUTION ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Load Dataset
dataset = get_dataset(CSV_PATH)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# 2. Initialize Model
model = Mamba3RadarModel(n_antennas=N_ANTENNAS, d_model=D_MODEL, n_layers=N_LAYERS).to(device)

# 3. Loss & Optimizer
# Complex MSE: Average distance in complex plane
criterion = lambda p, y: torch.mean(torch.abs(p - y)**2)
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)

# 4. Train
print(f"Starting training on {device}...")
model.train()

for epoch in range(10):
    total_loss = 0
    for x_batch, y_batch in loader:
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)
        
        optimizer.zero_grad()
        preds = model(x_batch)
        
        loss = criterion(preds, y_batch)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(loader)
    print(f"Epoch {epoch+1:02d} | Loss (Complex MSE): {avg_loss:.6f}")

# --- VALIDATION / INFERENCE ---
print("\nVerifying output shapes...")
model.eval()
with torch.no_grad():
    x_test, y_test = next(iter(loader))
    x_test = x_test.to(device)
    prediction = model(x_test)
    
    # Check Phase Consistency (Example on 1st antenna)
    true_phase = torch.angle(y_test[0, -1, 0])
    pred_phase = torch.angle(prediction[0, -1, 0])
    print(f"True Phase (Last Step, Ant 0): {true_phase.item():.4f}")
    print(f"Pred Phase (Last Step, Ant 0): {pred_phase.item():.4f}")
