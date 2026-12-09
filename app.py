import pickle
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Forex AI Signals", page_icon="📈")
st.title("📈 Forex AI - 5-Minute Signals")
st.write(
    "Saved Random Forest models using Yahoo Finance 5-minute candles. "
    "Signals refresh every 5 minutes and use completed candles."
)

pairs = {
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "USDJPY=X",
}

features = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "SMA_10",
    "SMA_50",
    "EMA_20",
    "RSI",
    "Return",
    "Prev_Close",
    "Prev_Return",
]

BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource(show_spinner=False)
def load_saved_model(pair):
    # FIX: accept both names - your files are forex_model_XXX.pkl
    candidates = [
        BASE_DIR / f"forex_model_{pair}.pkl",
        BASE_DIR / f"model_{pair}.pkl",
        BASE_DIR / f"model_{pair}.pkl".lower(),
    ]
    path = None
    for c in candidates:
        if c.exists():
            path = c
            break
    if path is None:
        raise FileNotFoundError(
            f"No model file for {pair}. Looked for forex_model_{pair}.pkl and model_{pair}.pkl in {BASE_DIR}"
        )
    with open(path, "rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, dict):
        model = obj.get("model") or obj.get("clf") or obj.get("estimator") or obj
        return model, obj.get("accuracy", None)
    return obj, None

@st.cache_data(ttl=300, show_spinner=False)
def load_history_yahoo(pair, yahoo_symbol):
    df = yf.download(
        yahoo_symbol,
        period="5d",
        interval="5m",
        progress=False,
        auto_adjust=False,
    )
    if df is None or df.empty:
        raise ValueError(f"No Yahoo data for {pair} ({yahoo_symbol})")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.columns = [str(c).capitalize() for c in df.columns]
    if "Volume" not in df.columns:
        df["Volume"] = 0
    df["Volume"] = 0

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")

    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df

def add_indicators(data):
    data = data.dropna().copy()
    data = data[~data.index.duplicated(keep="first")].copy()

    data["SMA_10"] = data["Close"].rolling(10).mean()
    data["SMA_50"] = data["Close"].rolling(50).mean()
    data["EMA_20"] = data["Close"].ewm(span=20, adjust=False).mean()

    delta = data["Close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = -delta.where(delta < 0, 0).rolling(14).mean()
    loss = loss.replace(0, 1e-10)
    data["RSI"] = 100 - (100 / (1 + (gain / loss)))

    data["Return"] = data["Close"].pct_change()
    data["Prev_Close"] = data["Close"].shift(1)
    data["Prev_Return"] = data["Return"].shift(1)

    previous_close = data["Close"].shift(1)
    true_range = pd.concat(
        [
            data["High"] - data["Low"],
            (data["High"] - previous_close).abs(),
            (data["Low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    data["ATR_14"] = true_range.rolling(14).mean()

    return data.dropna(subset=features + ["ATR_14"])

def make_trade_levels(entry, atr, direction):
    if direction == "NO TRADE":
        return {}
    risk_distance = atr * 1.5
    sign = 1 if direction == "BUY" else -1
    return {
        "Stop Loss": entry - sign * risk_distance,
        "TP1": entry + sign * risk_distance,
        "TP2": entry + sign * risk_distance * 2,
        "TP3": entry + sign * risk_distance * 3,
    }

def price_text(pair, value):
    decimals = 3 if pair.endswith("JPY") else 5
    return f"{value:.{decimals}f}"

def build_candle_chart(data, pair, levels, support, resistance, direction):
    candles = data.tail(100)
    last_candle = candles.index[-1]
    forecast_start = last_candle + pd.Timedelta(minutes=5)
    forecast_end = forecast_start + pd.Timedelta(minutes=5)

    figure = go.Figure()
    figure.add_trace(
        go.Candlestick(
            x=candles.index,
            open=candles["Open"],
            high=candles["High"],
            low=candles["Low"],
            close=candles["Close"],
            name=pair,
            increasing_line_color="#20c978",
            increasing_fillcolor="#20c978",
            decreasing_line_color="#f04452",
            decreasing_fillcolor="#f04452",
        )
    )
    for column, label, color in (
        ("SMA_10", "SMA 10", "#3478c8"),
        ("SMA_50", "SMA 50", "#8b69b0"),
        ("EMA_20", "EMA 20", "#df8298"),
    ):
        figure.add_trace(
            go.Scatter(
                x=candles.index,
                y=candles[column],
                mode="lines",
                name=label,
                line={"color": color, "width": 1.4},
            )
        )

    plotted_levels = {
        "Support": (support, "#8c969d", "dot"),
        "Resistance": (resistance, "#8c969d", "dot"),
    }
    if levels:
        direction_color = "#159a55" if direction == "BUY" else "#dc3545"
        profit_fill = (
            "rgba(21, 154, 85, 0.16)"
            if direction == "BUY"
            else "rgba(220, 53, 69, 0.16)"
        )
        plotted_levels.update(
            {
                "TP1": (levels["TP1"], direction_color, "dash"),
                "TP2": (levels["TP2"], direction_color, "dash"),
                "TP3": (levels["TP3"], direction_color, "solid"),
                "ENTRY": (float(data["Close"].iloc[-1]), "#858a95", "dash"),
                "STOP LOSS": (levels["Stop Loss"], "#f0a447", "solid"),
            }
        )
        entry = float(data["Close"].iloc[-1])
        target_three = levels["TP3"]
        stop = levels["Stop Loss"]
        profit_low, profit_high = sorted((entry, target_three))
        risk_low, risk_high = sorted((entry, stop))
        figure.add_shape(
            type="rect",
            x0=forecast_start,
            x1=forecast_end,
            y0=profit_low,
            y1=profit_high,
            fillcolor=profit_fill,
            line={"width": 0},
            layer="below",
        )
        figure.add_shape(
            type="rect",
            x0=forecast_start,
            x1=forecast_end,
            y0=risk_low,
            y1=risk_high,
            fillcolor="rgba(240, 164, 71, 0.20)",
            line={"width": 0},
            layer="below",
        )
        figure.add_annotation(
            x=forecast_start + (forecast_end - forecast_start) / 2,
            y=(profit_low + profit_high) / 2,
            text=f"PREDICTED {direction}",
            showarrow=False,
            bgcolor=direction_color,
            font={"color": "white", "size": 11},
            borderpad=4,
        )
    else:
        plotted_levels["ENTRY"] = (
            float(data["Close"].iloc[-1]),
            "#858a95",
            "dash",
        )
        figure.add_annotation(
            x=forecast_start + (forecast_end - forecast_start) / 2,
            y=float(data["Close"].iloc[-1]),
            text="PREDICTION: NO TRADE",
            showarrow=False,
            bgcolor="rgba(133, 138, 149, 0.9)",
            font={"color": "white", "size": 11},
            borderpad=4,
        )

    for label, (value, color, dash) in plotted_levels.items():
        figure.add_shape(
            type="line",
            x0=candles.index[0],
            x1=forecast_end,
            y0=value,
            y1=value,
            line={"color": color, "width": 1, "dash": dash},
        )
        figure.add_annotation(
            x=forecast_end,
            y=value,
            text=f"{label} {price_text(pair, value)}",
            showarrow=False,
            xanchor="left",
            bgcolor=color,
            font={"color": "white", "size": 10},
            borderpad=3,
        )

    price_values = [
        float(candles["Low"].min()),
        float(candles["High"].max()),
        support,
        resistance,
        *levels.values(),
    ]
    price_range = max(price_values) - min(price_values)
    padding = price_range * 0.08 if price_range > 0 else 0.0001
    figure.update_layout(
        title={"text": f"{pair} · 5-minute candles and prediction", "x": 0.01},
        template="plotly_white",
        height=620,
        hovermode="x unified",
        margin={"l": 20, "r": 145, "t": 55, "b": 25},
        legend={"orientation": "h", "x": 0, "y": 1.02},
        xaxis={
            "type": "date",
            "range": [candles.index[0], forecast_end + pd.Timedelta(minutes=20)],
            "rangeslider": {"visible": False},
            "showgrid": True,
            "gridcolor": "#eeeeee",
            "tickformat": "%H:%M",
        },
        yaxis={
            "title": "Price",
            "side": "right",
            "range": [min(price_values) - padding, max(price_values) + padding],
            "showgrid": True,
            "gridcolor": "#eeeeee",
        },
    )
    return figure

@st.fragment(run_every="300s")
def render_signals():
    st.caption(
        "Using Yahoo Finance 5-minute candles (works in Nigeria, no API key). "
        "Saved .pkl models are loaded, not retrained. Data refreshes every 5 minutes."
    )

    for name, yahoo_symbol in pairs.items():
        with st.spinner(f"Analyzing {name}..."):
            try:
                model, saved_accuracy = load_saved_model(name)
            except FileNotFoundError as e:
                st.error(str(e))
                continue
            except Exception as e:
                st.error(f"Could not load model for {name}: {e}")
                continue

            try:
                raw_data = load_history_yahoo(name, yahoo_symbol)
                data = add_indicators(raw_data)
                if data.empty:
                    st.error(f"No usable 5-minute Yahoo history for {name}.")
                    continue
            except Exception as e:
                st.error(f"Could not analyze {name} with Yahoo data: {e}")
                continue

        latest = data.iloc[-1]

        try:
            probabilities = model.predict_proba(data[features].iloc[[-1]])[0]
            classes = list(model.classes_)
            up_idx = classes.index(1) if 1 in classes else 1
            up_probability = float(probabilities[up_idx])
        except Exception as e:
            st.error(f"Model prediction failed for {name}: {e} — check features match training.")
            continue

        if up_probability > 0.55:
            direction = "BUY"
        elif up_probability < 0.45:
            direction = "SELL"
        else:
            direction = "NO TRADE"

        latest_time = data.index[-1]
        next_entry_time = latest_time + pd.Timedelta(minutes=5)
        signal_background = {
            "BUY": "#159a55",
            "SELL": "#dc3545",
            "NO TRADE": "#d7d9de",
        }[direction]

        st.markdown(
            f'<h3>{name} — <span style="background-color: {signal_background}; '
            f'color: white; padding: 2px 8px; border-radius: 4px; '
            f'display: inline-block;">{direction}</span></h3>',
            unsafe_allow_html=True,
        )
        acc_text = f"{saved_accuracy:.1%}" if saved_accuracy is not None else "Saved model"
        st.caption(
            f"Latest 5-min candle: {latest_time:%Y-%m-%d %H:%M %Z} · "
            f"Next 5-min prob: up {up_probability:.1%}, down {1 - up_probability:.1%} · "
            f"Model: forex_model_{name}.pkl ({acc_text}) · "
            f"Candles: {len(data):,} · "
            f"History: {data.index[0]:%Y-%m-%d} to {data.index[-1]:%Y-%m-%d} UTC"
        )

        entry = float(latest["Close"])
        atr = float(latest["ATR_14"])
        levels = make_trade_levels(entry, atr, direction)
        support = float(data["Low"].tail(20).min())
        resistance = float(data["High"].tail(20).max())

        cols = st.columns(5)
        cols[0].metric("Reference entry", price_text(name, entry))
        cols[1].metric("Stop loss", price_text(name, levels["Stop Loss"]) if levels else "—")
        for col, target in zip(cols[2:], ("TP1", "TP2", "TP3")):
            col.metric(target, price_text(name, levels[target]) if levels else "—")

        st.markdown("**Technical analysis**")
        trend = "Bullish" if latest["SMA_10"] > latest["SMA_50"] else "Bearish"
        ema_position = "above" if entry > latest["EMA_20"] else "below"
        rsi = float(latest["RSI"])
        rsi_reading = "overbought zone" if rsi >= 70 else "oversold zone" if rsi <= 30 else "neutral range"

        st.markdown(
            "\n".join(
                [
                    f"- **10 / 50-bar trend (5-min):** {trend} "
                    f"(SMA 10: {price_text(name, latest['SMA_10'])}; "
                    f"SMA 50: {price_text(name, latest['SMA_50'])})",
                    f"- **Price vs EMA 20:** {ema_position} ({price_text(name, latest['EMA_20'])})",
                    f"- **RSI (14):** {rsi:.1f} — {rsi_reading}",
                    f"- **ATR (14):** {price_text(name, atr)} average 5-min range",
                    f"- **20-bar support / resistance (100 mins):** "
                    f"{price_text(name, support)} / {price_text(name, resistance)}",
                    f"- **Model direction:** {direction} (BUY >55%, SELL <45%, else no trade)",
                ]
            )
        )

        chart = build_candle_chart(data, name, levels, support, resistance, direction)
        st.plotly_chart(chart, use_container_width=True)

        if levels:
            st.info(
                f"Entry window: next 5-min candle (about {next_entry_time:%H:%M %Z}) "
                f"if {direction} still applies. Reference entry {price_text(name, entry)} "
                "is not a guaranteed fill. Use SL/TP as levels. Reassess on refresh."
            )
        else:
            st.info("No entry now: probability between 45% and 55%. Wait for clearer signal.")
        st.caption(
            "TP1/TP2/TP3 are 1R/2R/3R, 1R = 1.5 x 14-bar ATR on 5-min candles. "
            "Probabilities do not guarantee future results."
        )
        st.divider()

render_signals()