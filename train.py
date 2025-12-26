"""
Train ConvLSTM model on historical SLA data.

Usage:
    python train.py

Input:
    - sla_2001_2024.nc: Historical SLA data (2001-2024)

Output:
    - best_model.pth: Trained model weights
"""
import os
import random

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from model import ConvLSTM
from utils import load_nc_data, MODEL_CONFIG

# ============ Configuration ============
SEED = 42
SEQUENCE_LENGTH = 7      # Use 7 days to predict next day
TRAIN_RATIO = 0.8        # 80% train, 20% validation
BATCH_SIZE = 16
NUM_EPOCHS = 10
LEARNING_RATE = 0.01
DATA_FILE = 'sla_2001_2024.nc'
MODEL_FILE = 'best_model.pth'
# ========================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def create_sequences(data, seq_len):
    """
    Create input-output sequences for training.

    Example: seq_len=7
        Input:  day[0:7]  -> Output: day[7]
        Input:  day[1:8]  -> Output: day[8]
        ...
    """
    x, y = [], []
    for i in range(len(data) - seq_len):
        x.append(data[i:i + seq_len])
        y.append(data[i + seq_len])
    return np.array(x), np.array(y)


class SLADataset(Dataset):
    """PyTorch Dataset for SLA sequences."""

    def __init__(self, x, y):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


def train():
    print(f"Device: {device}")
    print(f"Config: epochs={NUM_EPOCHS}, batch_size={BATCH_SIZE}, lr={LEARNING_RATE}")
    seed_everything(SEED)

    # Load data
    print(f"\nLoading {DATA_FILE}...")
    sla, _, _ = load_nc_data(DATA_FILE)
    sla = np.nan_to_num(sla, nan=0.0)
    sla = np.expand_dims(sla, axis=1)  # (time, 1, lat, lon)
    print(f"Data shape: {sla.shape}")

    # Create sequences
    x, y = create_sequences(sla, SEQUENCE_LENGTH)
    print(f"Samples: {len(x)} (input: {SEQUENCE_LENGTH} days -> output: 1 day)")

    # Split
    num_train = int(TRAIN_RATIO * len(x))
    train_loader = DataLoader(
        SLADataset(x[:num_train], y[:num_train]),
        batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        SLADataset(x[num_train:], y[num_train:]),
        batch_size=BATCH_SIZE, shuffle=False
    )
    print(f"Train: {num_train}, Val: {len(x) - num_train}")

    # Model
    model = ConvLSTM(**MODEL_CONFIG).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Train
    print("\nTraining...")
    best_val_loss = float('inf')

    for epoch in range(NUM_EPOCHS):
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in tqdm(train_loader, desc=f'Epoch {epoch+1}/{NUM_EPOCHS}'):
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            output = model(batch_x).squeeze(2)
            loss = criterion(output, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # Validate
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                output = model(batch_x).squeeze(2)
                val_loss += criterion(output, batch_y).item()
        val_loss /= len(val_loader)

        print(f'  Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), MODEL_FILE)
            print(f'  -> Saved (best)')

    print(f"\nDone! Model saved to {MODEL_FILE}")


if __name__ == '__main__':
    train()
