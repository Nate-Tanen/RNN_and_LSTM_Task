# RNN and LSTM Task

Predicting next-day stock closing price using AAPL data from Kaggle.

## Files

- `data.py` — loads stock CSVs, builds sliding-window datasets, splits into train/val/test
- `rnn/rnn.py` — vanilla RNN model definition
- `rnn/train.py` — trains the RNN, saves weights to `rnn/rnn_weights.pth`
- `lstm/lstm.py` — LSTM model definition
- `lstm/train.py` — trains the LSTM, saves weights to `lstm/lstm_weights.pth`
- `stock_market_eda.ipynb` — notebook for exploring the dataset

## Usage

```bash
pip install -r requirements.txt
python rnn/train.py
python lstm/train.py
```
