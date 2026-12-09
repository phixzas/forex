import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Forex AI Signals", page_icon="📈")
st.title("📈 Forex AI - Daily Signals")
st.write(
    "Daily Random Forest signals using Yahoo Finance history. "
    "Trade levels are ATR-based estimates for analysis, not guaranteed prices."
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


def add_indicators(data):
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data = data.dropna()
    data = data[~data.index.duplicated(keep="first")].copy()

    data["SMA_10"] = data["Close"].rolling(10).mean()
    data["SMA_50"] = data["Close"].rolling(50).mean()
    data["EMA_20"] = data["Close"].ewm(span=20, adjust=False).mean()
    delta = data["Close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = -delta.where(delta < 0, 0).rolling(14).mean()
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

    next_close = data["Close"].shift(-1)
    data["Target"] = (next_close > data["Close"]).where(next_close.notna())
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
    forecast_start = last_candle + pd.offsets.BDay(1)
    forecast_end = forecast_start + pd.offsets.BDay(1)

    figure = go.Figure()
    figure.add_trace(
        go.Candlestick(
            x=candles.index,
            open=candles["Open"],
            high=candles["High"],
            low=candles["Low"],
            close=candles["Close"],
            name=pair,
            increasing_line_color="#159a8c",
            increasing_fillcolor="#159a8c",
            decreasing_line_color="#e05a5a",
            decreasing_fillcolor="#e05a5a",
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
        plotted_levels.update(
            {
                "TP1": (levels["TP1"], "#21b6c3", "dash"),
                "TP2": (levels["TP2"], "#21b6c3", "dash"),
                "TP3": (levels["TP3"], "#21b6c3", "solid"),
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
            fillcolor="rgba(33, 182, 195, 0.16)",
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
            bgcolor="rgba(33, 182, 195, 0.9)",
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
    padding = price_range * 0.08
    figure.update_layout(
        title={"text": f"{pair} · Daily candles and prediction", "x": 0.01},
        template="plotly_white",
        height=620,
        hovermode="x unified",
        margin={"l": 20, "r": 145, "t": 55, "b": 25},
        legend={"orientation": "h", "x": 0, "y": 1.02},
        xaxis={
            "type": "date",
            "range": [candles.index[0], forecast_end + pd.offsets.BDay(3)],
            "rangeslider": {"visible": False},
            "showgrid": True,
            "gridcolor": "#eeeeee",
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


if st.button("🔄 Refresh signals"):
    for name, ticker in pairs.items():
        with st.spinner(f"Analyzing {name}..."):
            raw_data = yf.download(
                ticker, period="5y", interval="1d", auto_adjust=True
            )
            if raw_data.empty:
                st.error(f"No daily price history was returned for {name}.")
                continue
            data = add_indicators(raw_data)

        if data.empty:
            st.error(f"No usable daily price history was returned for {name}.")
            continue

        labeled_data = data.dropna(subset=["Target"])
        split = int(len(labeled_data) * 0.8)
        if split == 0 or split == len(labeled_data):
            st.error(f"Not enough labeled history to evaluate {name}.")
            continue

        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(
            labeled_data[features].iloc[:split],
            labeled_data["Target"].iloc[:split].astype(int),
        )
        accuracy = model.score(
            labeled_data[features].iloc[split:],
            labeled_data["Target"].iloc[split:].astype(int),
        )
        latest = data.iloc[-1]
        probabilities = model.predict_proba(data[features].iloc[[-1]])[0]
        up_class = 1 if 1 in model.classes_ else None
        up_probability = (
            float(probabilities[list(model.classes_).index(up_class)])
            if up_class is not None
            else 0.0
        )

        if up_probability > 0.55:
            direction = "BUY"
        elif up_probability < 0.45:
            direction = "SELL"
        else:
            direction = "NO TRADE"

        st.subheader(f"{name} — {direction}")
        st.caption(
            f"Latest daily candle: {data.index[-1].date()} · "
            f"Next-daily-candle probability: up {up_probability:.1%}, "
            f"down {1 - up_probability:.1%} · "
            f"Chronological holdout accuracy: {accuracy:.1%}"
        )

        entry = float(latest["Close"])
        atr = float(latest["ATR_14"])
        levels = make_trade_levels(entry, atr, direction)
        support = float(data["Low"].tail(20).min())
        resistance = float(data["High"].tail(20).max())
        decimals = 3 if name.endswith("JPY") else 5

        metric_columns = st.columns(5)
        metric_columns[0].metric("Reference entry", price_text(name, entry))
        metric_columns[1].metric(
            "Stop loss",
            price_text(name, levels["Stop Loss"]) if levels else "—",
        )
        for column, target in zip(metric_columns[2:], ("TP1", "TP2", "TP3")):
            column.metric(
                target,
                price_text(name, levels[target]) if levels else "—",
            )

        st.markdown("**Technical analysis**")
        trend = "Bullish" if latest["SMA_10"] > latest["SMA_50"] else "Bearish"
        ema_position = "above" if entry > latest["EMA_20"] else "below"
        rsi = float(latest["RSI"])
        if rsi >= 70:
            rsi_reading = "overbought zone"
        elif rsi <= 30:
            rsi_reading = "oversold zone"
        else:
            rsi_reading = "neutral range"

        st.markdown(
            "\n".join(
                [
                    f"- **Short/medium trend:** {trend} "
                    f"(SMA 10: {price_text(name, latest['SMA_10'])}; "
                    f"SMA 50: {price_text(name, latest['SMA_50'])})",
                    f"- **Price vs EMA 20:** {ema_position} "
                    f"({price_text(name, latest['EMA_20'])})",
                    f"- **RSI (14):** {rsi:.1f} — {rsi_reading}",
                    f"- **ATR (14):** {price_text(name, atr)} average daily range",
                    f"- **20-day support / resistance:** "
                    f"{price_text(name, support)} / {price_text(name, resistance)}",
                    f"- **Model direction:** {direction} "
                    f"(BUY above 55%, SELL below 45%, otherwise no trade)",
                ]
            )
        )

        chart = build_candle_chart(data, name, levels, support, resistance, direction)
        st.plotly_chart(chart, use_container_width=True)

        st.info(
            "Timing: this model uses completed daily candles and forecasts the next "
            "daily candle. Review the signal after the daily candle closes; the "
            "reference entry is the latest close, not a live quote or guaranteed fill. "
            "The app does not calculate an intraday entry time."
        )
        st.caption(
            "TP1/TP2/TP3 are 1R/2R/3R from the reference entry, with 1R = 1.5 × "
            f"ATR. Price values are rounded to {decimals} decimals. "
            "Model probabilities and historical accuracy do not guarantee future results."
        )
        st.divider()
else:
    st.info("Select **Refresh signals** to train the models and view today's analysis.")
