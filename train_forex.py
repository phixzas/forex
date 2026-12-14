import pickle
import yfinance as yf
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

features = ["Open","High","Low","Close","Volume","SMA_10","SMA_50","EMA_20","RSI","Return","Prev_Close","Prev_Return"]
pairs = {"EURUSD": "EURUSD=X", "GBPUSD": "GBPUSD=X", "USDJPY": "USDJPY=X"}

def add_indicators(df):
    df = df.copy()
    df["SMA_10"] = df["Close"].rolling(10).mean()
    df["SMA_50"] = df["Close"].rolling(50).mean()
    df["EMA_20"] = df["Close"].ewm(span=20, adjust=False).mean()
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = -delta.where(delta < 0, 0).rolling(14).mean().replace(0, 1e-10)
    df["RSI"] = 100 - (100 / (1 + (gain / loss)))
    df["Return"] = df["Close"].pct_change()
    df["Prev_Close"] = df["Close"].shift(1)
    df["Prev_Return"] = df["Return"].shift(1)
    df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)
    return df.dropna()

for pair, symbol in pairs.items():
    print(f"Training {pair}...")
    df = yf.download(symbol, period="60d", interval="5m", progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).capitalize() for c in df.columns]
    df["Volume"] = 0
    df = add_indicators(df)
    print(f"  Candles: {len(df)}")
    model = RandomForestClassifier(n_estimators=100, max_depth=14, min_samples_leaf=5, n_jobs=-1, random_state=42)
    model.fit(df[features], df["Target"])
    with open(f"forex_model_{pair}.pkl", "wb") as f:
        pickle.dump(model, f, protocol=4)
    print(f"  Saved forex_model_{pair}.pkl")

print("Done!")
