import streamlit as st
import yfinance as yf
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Forex AI Signals", page_icon="📈")
st.title("📈 Forex AI - Daily Signals")
st.write("Model: Random Forest | Data: Yahoo Finance 5y Daily | Threshold: 0.55")

pairs = {
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "USDJPY=X"
}

features = ['Open','High','Low','Close','Volume','SMA_10','SMA_50','EMA_20','RSI','Return','Prev_Close','Prev_Return']

if st.button("🔄 Retrain & Get Today's Signals"):
    for name, ticker in pairs.items():
        with st.spinner(f"Training {name}..."):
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
            df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
            df = df.dropna()

            X = df[features]
            y = df['Target']
            split = int(len(df)*0.8)
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X[:split], y[:split])
            acc = model.score(X[split:], y[split:])
            prob = model.predict_proba(X.iloc[[-1]])[0][1]
            signal = "🟢 BUY" if prob > 0.55 else "🔴 NO TRADE"
            if prob < 0.45:
                signal = "🔴 SELL BIAS (but model only buys)" 

            st.subheader(f"{name} - {signal}")
            st.write(f"**Up Probability:** {prob:.2%} | **Accuracy:** {acc:.2%} | **Last Close:** {df['Close'].iloc[-1]:.4f}")
            st.line_chart(df['Close'].tail(100))
            st.divider()

    st.success("Done! Trade for today: BUY only pairs with >55%")
else:
    st.info("Click the button above to train and see today's signals.")
    st.write("**How to use:**")
    st.write("- Model Day: 00:00 UTC (1am WAT) to 00:00 UTC next day")
    st.write("- Enter in morning, Close before 11pm WAT")
    st.write("- Demo only, risk 1% per trade")