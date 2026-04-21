import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_DIR = os.path.join(os.path.dirname(__file__), "archive", "stocks")
FEATURES = ["Open", "High", "Low", "Close", "Volume"]
WINDOW_SIZE = 30


class StockDataset(Dataset):
    """
    Sliding-window dataset for next-day close price prediction.

    Each sample:
        X  : (window_size, 5)  — OHLCV for the past `window_size` trading days (normalised)
        y  : (1,)              — next-day Close price (normalised)

    Attributes
    ----------
    data          : np.ndarray  (N, 5)   raw OHLCV values
    labels        : np.ndarray  (N,)     raw next-day close values
    data_tensors  : torch.Tensor (M, window_size, 5)  normalised input windows
    labels_tensors: torch.Tensor (M, 1)               normalised targets
    scale_min     : np.ndarray  (5,)     per-feature min used for normalisation
    scale_max     : np.ndarray  (5,)     per-feature max used for normalisation
    """

    def __init__(self, df: pd.DataFrame, window_size: int = WINDOW_SIZE):
        raw = df[FEATURES].values.astype(np.float32)  # (N, 5)

        # min-max normalise each feature to [0, 1]
        self.scale_min = raw.min(axis=0)
        self.scale_max = raw.max(axis=0)
        normed = (raw - self.scale_min) / (self.scale_max - self.scale_min + 1e-8)

        # raw arrays (before windowing) — useful for inspection / inverse transform
        self.data = raw                          # (N, 5)
        # labels = next-day close in raw space; index of Close in FEATURES is 3
        close_idx = FEATURES.index("Close")
        self.labels = raw[1:, close_idx]        # (N-1,)

        # build sliding windows
        xs, ys = [], []
        for i in range(len(normed) - window_size):
            xs.append(normed[i : i + window_size])          # (window_size, 5)
            ys.append(normed[i + window_size, close_idx])   # scalar

        self.data_tensors   = torch.tensor(np.array(xs), dtype=torch.float32)  # (M, W, 5)
        self.labels_tensors = torch.tensor(np.array(ys), dtype=torch.float32).unsqueeze(1)  # (M, 1)

    def __len__(self):
        return len(self.data_tensors)

    def __getitem__(self, idx):
        return self.data_tensors[idx], self.labels_tensors[idx]

    def inverse_transform_close(self, normed_close: torch.Tensor) -> torch.Tensor:
        """Convert normalised close predictions back to original price scale."""
        close_idx = FEATURES.index("Close")
        lo = self.scale_min[close_idx]
        hi = self.scale_max[close_idx]
        return normed_close * (hi - lo + 1e-8) + lo


def split_dataset(dataset: StockDataset, train_frac: float = 0.7, val_frac: float = 0.15):
    """Chronological train/val/test split (no shuffling across splits)."""
    n = len(dataset)
    train_end = int(n * train_frac)
    val_end   = int(n * (train_frac + val_frac))
    train = torch.utils.data.Subset(dataset, range(0, train_end))
    val   = torch.utils.data.Subset(dataset, range(train_end, val_end))
    test  = torch.utils.data.Subset(dataset, range(val_end, n))
    return train, val, test


def load_stock(ticker: str) -> pd.DataFrame:
    fp = os.path.join(DATA_DIR, f"{ticker}.csv")
    if not os.path.exists(fp):
        raise FileNotFoundError(f"No data found for ticker '{ticker}' at {fp}")
    df = pd.read_csv(fp, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df


if __name__ == "__main__":
    print(f"Device: {DEVICE}")

    df = load_stock("AAPL")
    print(f"Loaded AAPL: {df.shape} rows")

    dataset = StockDataset(df, window_size=WINDOW_SIZE)
    print(f"Samples      : {len(dataset)}")
    print(f"data shape   : {dataset.data.shape}")
    print(f"labels shape : {dataset.labels.shape}")
    print(f"X[0] shape   : {dataset.data_tensors[0].shape}")
    print(f"y[0]         : {dataset.labels_tensors[0].item():.4f}")

    train, val, test = split_dataset(dataset)
    print(f"Train: {len(train)}  Val: {len(val)}  Test: {len(test)}")

    loader = DataLoader(train, batch_size=32, shuffle=False)
    x_batch, y_batch = next(iter(loader))
    print(f"Batch X: {x_batch.shape}  Batch y: {y_batch.shape}")
