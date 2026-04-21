import torch
import torch.nn as nn


class StockRNN(nn.Module):
    def __init__(self, input_size: int = 5, hidden_size: int = 64, num_layers: int = 1):
        super().__init__()
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, input_size)
        out, _ = self.rnn(x)
        last = out[:, -1, :]        # (batch, hidden_size)
        return self.fc(last)        # (batch, 1)


if __name__ == "__main__":
    model = StockRNN()
    print(model)
    dummy = torch.randn(32, 30, 5)
    pred = model(dummy)
    print(f"Output shape: {pred.shape}")  # expect (32, 1)
