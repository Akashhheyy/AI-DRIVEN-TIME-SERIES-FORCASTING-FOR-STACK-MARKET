# 📈 AI Stock Price Forecasting — College Edition

A complete Machine Learning project for time-series stock price prediction.
Built with Python, Flask, scikit-learn, and Plotly.

---

## 🚀 Quick Start (Run Locally)

### Step 1: Install Python
Make sure Python 3.9+ is installed. Check with:
```
python --version
```

### Step 2: Install dependencies
```bash
py -m pip install -r requirements.txt
```

### Step 3: Run the apppy
```bash
python app.py
```

### Step 4: Open your browser
Go to: **http://localhost:5000**

---

## 🧠 How It Works

### Features Used:
- **Price-based**: Open, High, Low, Close
- **Moving Averages**: MA7, MA21, MA50
- **Momentum**: RSI (Relative Strength Index)
- **Trend**: MACD (EMA12 - EMA26)
- **Volatility**: Bollinger Band Width
- **Lag features**: Lag1, Lag3, Lag7

### Models Available:
| Model | Description |
|-------|-------------|
| Random Forest | Ensemble of decision trees |
| Gradient Boosting | Sequential tree boosting (XGBoost-style) |
| Linear Regression | Baseline linear model |

### Metrics Explained:
- **RMSE** — Root Mean Square Error (lower = better)
- **MAE** — Mean Absolute Error (lower = better)
- **R²** — Coefficient of determination (1.0 = perfect)
- **MAPE** — Mean Absolute Percentage Error
- **Accuracy** — 100 - MAPE (higher = better)

---

## 📁 Project Structure
```
stock_forecaster/
├── app.py              ← Flask backend + ML logic
├── requirements.txt    ← Python dependencies
├── README.md           ← This file
└── templates/
    └── index.html      ← Frontend UI
```

---

## 🌐 Supported Stocks
- US Stocks: AAPL, TSLA, MSFT, GOOGL, NVDA, etc.
- Indian Stocks: RELIANCE.NS, TCS.NS, INFY.NS, etc.
- Any symbol from Yahoo Finance works!

---

## ⚠️ Disclaimer
This is an educational project. Predictions are NOT financial advice.
Stock markets are influenced by many unpredictable factors.

---

## 📚 Learning Concepts Covered
- Time-series forecasting
- Feature engineering (technical indicators)
- Train/test splitting
- Model evaluation metrics
- REST API with Flask
- Interactive data visualization
