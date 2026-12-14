import yfinance as yf
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier

pairs = {
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "USDJPY=X"
}

features = ['Open','High','Low','Close','Volume','SMA_10','SMA_50','EMA_20','RSI','Return','Prev_Close','Prev_Return']
PREDICTION_HORIZON_DAYS = 1

for name, ticker in pairs.items():
    print(f"\n--- Training {name} ---")
    df = yf.download(ticker, period="5y", interval="1d", auto_adjust=True)
    df.columns = df.columns.get_level_values(0)
    df = df.dropna()
    df = df[~df.index.duplicated(keep='first')]

    df['SMA_10'] = df['Close'].rolling(10).mean()
    df['SMA_50'] = df['Close'].rolling(50).mean()
    df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()
    delta = df['Close'].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = -delta.where(delta < 0, 0).rolling(14).mean()
    df['RSI'] = 100 - (100 / (1 + (gain/loss)))
    df['Return'] = df['Close'].pct_change()
    df['Prev_Close'] = df['Close'].shift(1)
    df['Prev_Return'] = df['Return'].shift(1)
    df['Target'] = (
        df['Close'].shift(-PREDICTION_HORIZON_DAYS) > df['Close']
    ).astype(int)
    df = df.dropna()

    X = df[features]
    y = df['Target']
    split = int(len(df)*0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    acc = model.score(X_test, y_test)

    # Backtest with 0.55 threshold
    proba = model.predict_proba(X_test)[:,1]
    pred = (proba > 0.55).astype(int)
    strat = (pred * df.iloc[split:]['Return']).sum()

    print(f"{name} Accuracy: {acc:.2%}, Backtest (55%): {strat:.2%}")

    # Save each model
    joblib.dump(model, f"forex_model_{name}.pkl")

    # Tomorrow signal
    proba_tomorrow = model.predict_proba(X.iloc[[-1]])[0][1]
    signal = "BUY" if proba_tomorrow > 0.55 else "SELL" if proba_tomorrow < 0.45 else "NO TRADE"
    print(f"{name} Next-Trading-Day Up Prob: {proba_tomorrow:.2%} -> {signal}")

print("\nDone! 3 models saved.")