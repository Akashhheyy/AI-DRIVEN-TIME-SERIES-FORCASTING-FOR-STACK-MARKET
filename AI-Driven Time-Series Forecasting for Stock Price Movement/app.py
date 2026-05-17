from flask import Flask, render_template, request, jsonify
import yfinance as yf
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import plotly.graph_objects as go
import plotly.utils
import json
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

POPULAR_STOCKS = [
    {"symbol": "AAPL", "name": "Apple Inc."},
    {"symbol": "GOOGL", "name": "Alphabet (Google)"},
    {"symbol": "MSFT", "name": "Microsoft Corp."},
    {"symbol": "TSLA", "name": "Tesla Inc."},
    {"symbol": "AMZN", "name": "Amazon.com Inc."},
    {"symbol": "NVDA", "name": "NVIDIA Corp."},
    {"symbol": "META", "name": "Meta Platforms"},
    {"symbol": "NFLX", "name": "Netflix Inc."},
    {"symbol": "AMD", "name": "Advanced Micro Devices"},
    {"symbol": "INTC", "name": "Intel Corp."},
    {"symbol": "JPM", "name": "JPMorgan Chase"},
    {"symbol": "RELIANCE.NS", "name": "Reliance Industries"},
    {"symbol": "TCS.NS", "name": "Tata Consultancy"},
    {"symbol": "INFY.NS", "name": "Infosys Ltd."},
]

def fetch_stock_data(symbol, period="1y"):
    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period)
    if df.empty:
        raise ValueError(f"No data found for symbol: {symbol}")
    df = df.reset_index()
    df['Date'] = pd.to_datetime(df['Date']).dt.tz_localize(None)
    return df, ticker.info

def add_features(df):
    df = df.copy()
    df['MA7'] = df['Close'].rolling(7).mean()
    df['MA21'] = df['Close'].rolling(21).mean()
    df['MA50'] = df['Close'].rolling(50).mean()
    df['EMA12'] = df['Close'].ewm(span=12).mean()
    df['EMA26'] = df['Close'].ewm(span=26).mean()
    df['MACD'] = df['EMA12'] - df['EMA26']
    df['Volume_MA'] = df['Volume'].rolling(7).mean()
    df['Price_Change'] = df['Close'].pct_change()
    df['High_Low_Ratio'] = df['High'] / df['Low']
    df['Daily_Return'] = df['Close'].diff()
    delta = df['Close'].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    df['RSI'] = 100 - (100 / (1 + rs))
    df['BB_Middle'] = df['Close'].rolling(20).mean()
    bb_std = df['Close'].rolling(20).std()
    df['BB_Upper'] = df['BB_Middle'] + 2 * bb_std
    df['BB_Lower'] = df['BB_Middle'] - 2 * bb_std
    df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / df['BB_Middle']
    df['Lag1'] = df['Close'].shift(1)
    df['Lag3'] = df['Close'].shift(3)
    df['Lag7'] = df['Close'].shift(7)
    return df

def train_and_predict(df, model_type, forecast_days):
    df = add_features(df)
    df = df.dropna()

    feature_cols = ['Open', 'High', 'Low', 'Volume', 'MA7', 'MA21', 'MA50',
                    'MACD', 'RSI', 'BB_Width', 'High_Low_Ratio',
                    'Price_Change', 'Lag1', 'Lag3', 'Lag7']

    X = df[feature_cols].values
    y = df['Close'].values

    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

    split = int(len(X) * 0.8)
    X_train, X_test = X_scaled[:split], X_scaled[split:]
    y_train, y_test = y_scaled[:split], y_scaled[split:]

    if model_type == "linear":
        model = LinearRegression()
    elif model_type == "random_forest":
        model = RandomForestRegressor(n_estimators=150, max_depth=10, random_state=42)
    elif model_type == "gradient_boost":
        model = GradientBoostingRegressor(n_estimators=150, learning_rate=0.08, max_depth=5, random_state=42)
    else:
        model = RandomForestRegressor(n_estimators=150, random_state=42)

    model.fit(X_train, y_train)

    y_pred_scaled = model.predict(X_test)
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
    y_actual = scaler_y.inverse_transform(y_test.reshape(-1, 1)).ravel()

    mse = mean_squared_error(y_actual, y_pred)
    mae = mean_absolute_error(y_actual, y_pred)
    r2 = r2_score(y_actual, y_pred)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((y_actual - y_pred) / (y_actual + 1e-9))) * 100
    accuracy = max(0, 100 - mape)

    # Future forecast
    last_features = X_scaled[-1].copy()
    future_predictions = []
    current_price = df['Close'].iloc[-1]

    for i in range(forecast_days):
        pred_scaled = model.predict(last_features.reshape(1, -1))[0]
        pred_price = scaler_y.inverse_transform([[pred_scaled]])[0][0]
        noise = np.random.normal(0, 0.003)
        pred_price *= (1 + noise)
        future_predictions.append(pred_price)
        last_features = np.roll(last_features, -1)
        last_features[-1] = pred_scaled

    test_dates = df['Date'].iloc[split:].tolist()
    last_date = df['Date'].iloc[-1]
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1),
                                  periods=forecast_days, freq='B').tolist()

    return {
        "historical": {
            "dates": [d.strftime('%Y-%m-%d') for d in df['Date'].tolist()],
            "actual": df['Close'].tolist(),
            "ma7": df['MA7'].tolist(),
            "ma21": df['MA21'].tolist(),
            "rsi": df['RSI'].tolist(),
            "bb_upper": df['BB_Upper'].tolist(),
            "bb_lower": df['BB_Lower'].tolist(),
            "volume": df['Volume'].tolist(),
        },
        "test": {
            "dates": [d.strftime('%Y-%m-%d') for d in test_dates],
            "actual": y_actual.tolist(),
            "predicted": y_pred.tolist(),
        },
        "forecast": {
            "dates": [d.strftime('%Y-%m-%d') for d in future_dates],
            "prices": future_predictions,
        },
        "metrics": {
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "r2": round(r2, 4),
            "mape": round(mape, 2),
            "accuracy": round(accuracy, 2),
        },
        "current_price": round(current_price, 2),
        "forecast_change": round(((future_predictions[-1] - current_price) / current_price) * 100, 2) if future_predictions else 0,
    }

@app.route('/')
def index():
    return render_template('index.html', stocks=POPULAR_STOCKS)

@app.route('/api/forecast', methods=['POST'])
def forecast():
    try:
        data = request.json
        symbol = data.get('symbol', 'AAPL').upper().strip()
        period = data.get('period', '1y')
        model_type = data.get('model', 'random_forest')
        forecast_days = int(data.get('forecast_days', 30))
        forecast_days = min(max(forecast_days, 5), 90)

        df, info = fetch_stock_data(symbol, period)
        results = train_and_predict(df, model_type, forecast_days)

        company_name = info.get('longName', symbol)
        currency = info.get('currency', 'USD')
        sector = info.get('sector', 'N/A')
        market_cap = info.get('marketCap', None)

        return jsonify({
            "success": True,
            "symbol": symbol,
            "company_name": company_name,
            "currency": currency,
            "sector": sector,
            "market_cap": f"{market_cap:,.0f}" if market_cap else "N/A",
            **results
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

@app.route('/api/stocks')
def get_stocks():
    return jsonify(POPULAR_STOCKS)

if __name__ == '__main__':
    print("\n" + "="*55)
    print("  📈 AI Stock Forecasting — College Edition")
    print("="*55)
    print("  🌐 Open your browser and go to:")
    print("     http://localhost:5000")
    print("="*55 + "\n")
    app.run(debug=True, port=5000)
