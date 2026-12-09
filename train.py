import yfinance as yf
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier

# 1. Download fresh data
df = yf.download("EURUSD=X", period="5y", interval="1d", auto_adjust=True)
df.columns = df.columns.get_level_values(0)
df = df.dropna()
df = df[~df.index.duplicated(keep='first')]

# 2. Features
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
df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
df = df.dropna()

features = ['Open','High','Low','Close','Volume','SMA_10','SMA_50','EMA_20','RSI','Return','Prev_Close','Prev_Return']
X = df[features]
y = df['Target']

# 3. Retrain
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# 4. Save new model + Predict tomorrow
joblib.dump(model, "forex_model.pkl")
proba = model.predict_proba(X.iloc[[-1]])[0][1]
print(f"Model retrained. Tomorrow Up probability: {proba:.2%}")
print(f"Signal: {'BUY' if proba > 0.55 else 'NO TRADE'}")