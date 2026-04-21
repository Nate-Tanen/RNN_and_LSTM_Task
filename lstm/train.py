import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from data import load_stock, StockDataset, split_dataset, DEVICE
from lstm import StockLSTM

# ── Hyperparameters ──────────────────────────────────────────────────────────
TICKER      = "AAPL"
WINDOW_SIZE = 30
BATCH_SIZE  = 32
HIDDEN_SIZE = 64
NUM_LAYERS  = 1
EPOCHS      = 13
LR          = 1e-3

# ── Data ─────────────────────────────────────────────────────────────────────
df      = load_stock(TICKER)
dataset = StockDataset(df, window_size=WINDOW_SIZE)
train_set, val_set, test_set = split_dataset(dataset)

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=False)
val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE, shuffle=False)

# ── Model, loss, optimiser ───────────────────────────────────────────────────
model     = StockLSTM(input_size=5, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS).to(DEVICE)
criterion = nn.MSELoss()
optimiser = torch.optim.Adam(model.parameters(), lr=LR)

# ── Training loop ────────────────────────────────────────────────────────────
train_losses, val_losses = [], []

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_loss = 0.0
    for x, y in train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimiser.zero_grad()
        pred = model(x)
        loss = criterion(pred, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimiser.step()
        train_loss += loss.item() * len(x)
    train_loss /= len(train_set)

    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            pred = model(x)
            val_loss += criterion(pred, y).item() * len(x)
    val_loss /= len(val_set)

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    print(f"Epoch {epoch:3d}/{EPOCHS}  train_loss={train_loss:.6f}  val_loss={val_loss:.6f}")

# ── Save weights ─────────────────────────────────────────────────────────────
weights_path = os.path.join(os.path.dirname(__file__), "lstm_weights.pth")
torch.save(model.state_dict(), weights_path)
print(f"Saved {weights_path}")

# ── Loss plot ─────────────────────────────────────────────────────────────────
epochs = range(1, EPOCHS + 1)
plt.plot(epochs, train_losses, label="train")
plt.plot(epochs, val_losses,   label="val")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("LSTM Training Loss")
plt.legend()
plt.tight_layout()
plt.show()
