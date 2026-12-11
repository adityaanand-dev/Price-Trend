# Price Trend — Real-Time Stock Market Analysis & LSTM Prediction Dashboard

A Python + Streamlit web application combining **live/intraday market monitoring**, **multi-indicator technical buy/sell signals**, **deep-learning stock price prediction (LSTM)**, and **fundamental analysis** using public Yahoo Finance data.

---

## Key Features

- **Real-Time Quote & Alerts**: Fetches latest price, change %, open, day high/low, 52-week range, pre/post-market prices, and configurable price threshold alerts.
- **Automatic Currency & Timezone Localization**:
  - Indian equities (`.NS`, `.BO`, `INR`, NSE/BSE) automatically display in **`Rs.`** (`INR`) with `Asia/Kolkata` intraday timestamps and Market Cap in **Crores (Cr)**.
  - International equities outside India display in **`$`** (`USD`) with exchange-local intraday timestamps.
- **Intraday & Historical Technical Charts**: Configurable 1m–1h intraday bars plus historical charts with SMA (20/50/200), Bollinger Bands, Volume, MACD (with Buy/Sell crossover markers), and RSI.
- **Weighted Buy/Sell Signal Engine (`signals.py`)**: Scores 7 technical indicators (RSI, MACD, SMA Cross, Price/SMA, Bollinger Bands, Volume, Short-Term Trend) into a composite `STRONG BUY` / `BUY` / `HOLD` / `SELL` / `STRONG SELL` verdict.
- **AI Price Prediction & Evaluation (`predictor.py` + `keras_model.h5`)**:
  - Uses a 4-layer stacked **LSTM** (`50 → 60 → 80 → 120` units with Dropout + `Dense(1)`) trained on 100-day closing price windows (with an automatic Ridge Autoregressive fallback if TensorFlow is unavailable).
  - Evaluates out-of-sample performance on a strict 70/30 chronological split (train-only MinMax scaling to prevent data leakage) and reports **RMSE**, **MAE**, **MAPE**, **$R^2$**, and **Directional Accuracy (%)**, alongside an iterative **1–15 trading-day forecast**.
- **Fundamentals, Options & News**: Company overview, Income Statement / Balance Sheet / Cash Flow, Analyst Recommendations, Institutional Holders, Options Chain (with dynamic expiry selection), and latest news.

---

## Project Structure

```text
Price Trend/
├── app.py               # Main Streamlit dashboard UI
├── data_fetcher.py      # yfinance data retrieval, currency/timezone detection & technical indicators
├── signals.py           # 7-indicator rule-based Buy/Sell signal engine
├── predictor.py         # LSTM inference, metrics (RMSE/MAE/MAPE/R²/DirAcc) & multi-day forecast
├── alert_utils.py       # Price threshold alert utilities
├── keras_model.h5       # Pre-trained 4-layer Keras LSTM model (input shape: 100 x 1)
├── LSTM Model.ipynb     # Training & evaluation notebook (JSWSTEEL.NS)
├── requirements.txt     # Python dependencies
└── deployment.md        # Local, Streamlit Cloud, and Docker deployment instructions
```

---

## Setup & Running Locally

```bash
cd "Price Trend"
pip install -r requirements.txt
python -m streamlit run app.py
```

### Example Tickers
- **India (NSE / BSE — shown in `Rs.`)**: `JSWSTEEL.NS`, `TCS.NS`, `RELIANCE.NS`, `INFY.NS`, `HDFCBANK.NS`, `SBIN.NS`
- **Outside India (shown in `$`)**: `AAPL`, `MSFT`, `NVDA`, `GOOGL`, `TSLA`

---

## Known Limitations
- **Data Delay**: Free Yahoo Finance quotes/intraday bars are typically delayed by ~15 minutes during market hours and reflect the previous trading session when markets are closed.
- **Educational Purpose**: Predictions and technical signals are for academic/research demonstration only and do not constitute financial advice.
