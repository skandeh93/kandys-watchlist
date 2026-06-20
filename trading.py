import os
import subprocess
import sys

import streamlit as st
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go

from ta.trend import EMAIndicator
from ta.momentum import RSIIndicator


st.set_page_config(page_title="Kandy's Watchlist", layout="wide")
st.title("📈 Kandy's Watchlist")

RESULTS_FILE = "scanner_results.csv"
WATCHLIST_FILE = "watchlist.csv"
SCANNER_FILE_OPTIONS = ["trading_scanner1.py", "trading_scanner.py"]

DEFAULT_SYMBOLS = [
    "MSFT", "AAPL", "GOOG", "NVDA", "SPY",
    "BTC-USD", "ADA-USD", "EURUSD=X", "JPY=X"
]


def load_watchlist():
    if not os.path.exists(WATCHLIST_FILE):
        pd.DataFrame({"Symbol": DEFAULT_SYMBOLS}).to_csv(WATCHLIST_FILE, index=False)
        return DEFAULT_SYMBOLS

    watchlist_df = pd.read_csv(WATCHLIST_FILE)

    if "Symbol" not in watchlist_df.columns:
        pd.DataFrame({"Symbol": DEFAULT_SYMBOLS}).to_csv(WATCHLIST_FILE, index=False)
        return DEFAULT_SYMBOLS

    symbols = (
        watchlist_df["Symbol"]
        .dropna()
        .astype(str)
        .str.strip()
        .str.upper()
        .tolist()
    )

    return symbols if symbols else DEFAULT_SYMBOLS


def save_watchlist(symbols):
    clean_symbols = []

    for symbol in symbols:
        symbol = str(symbol).strip().upper()
        if symbol and symbol not in clean_symbols:
            clean_symbols.append(symbol)

    pd.DataFrame({"Symbol": clean_symbols}).to_csv(WATCHLIST_FILE, index=False)


watchlist_symbols = load_watchlist()

if os.path.exists(RESULTS_FILE):
    scanner_df_for_select = pd.read_csv(RESULTS_FILE)
    scanner_symbols_for_select = (
        scanner_df_for_select["Symbol"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )
else:
    scanner_symbols_for_select = watchlist_symbols


st.subheader("🔄 Data Refresh")

if st.button("Refresh Scanner Data"):
    scanner_file = None

    for file in SCANNER_FILE_OPTIONS:
        if os.path.exists(file):
            scanner_file = file
            break

    if scanner_file:
        with st.spinner("Running scanner..."):
            subprocess.run([sys.executable, scanner_file])
        st.success("Scanner refreshed successfully.")
        st.rerun()
    else:
        st.error("No scanner file found.")


with st.sidebar.expander("⚙️ Settings", expanded=False):
    st.subheader("Watchlist Manager")

    st.write("Current scanner assets:")

    for symbol_item in watchlist_symbols:
        st.write(f"• {symbol_item}")

    st.divider()

    new_symbol = st.text_input("Add symbol")

    if st.button("Add to Watchlist"):
        new_symbol = new_symbol.strip().upper()

        if new_symbol:
            if new_symbol not in watchlist_symbols:
                watchlist_symbols.append(new_symbol)
                save_watchlist(watchlist_symbols)
                st.success(f"Added {new_symbol}")
                st.rerun()
            else:
                st.warning(f"{new_symbol} already exists.")

    remove_symbol = st.selectbox(
        "Remove symbol",
        options=[""] + watchlist_symbols
    )

    if st.button("Remove from Watchlist"):
        if remove_symbol in watchlist_symbols:
            watchlist_symbols.remove(remove_symbol)
            save_watchlist(watchlist_symbols)
            st.success(f"Removed {remove_symbol}")
            st.rerun()

    st.info("After changing the watchlist, use Refresh Scanner Data on the main page.")


def get_number(value):
    if hasattr(value, "iloc"):
        return float(value.iloc[0])
    return float(value)


def add_indicators(data):
    close = data["Close"].squeeze()
    data["EMA50"] = EMAIndicator(close=close, window=50).ema_indicator()
    data["EMA200"] = EMAIndicator(close=close, window=200).ema_indicator()
    data["RSI"] = RSIIndicator(close=close, window=14).rsi()
    return data


def get_trend(data):
    latest = data.iloc[-1]

    price = get_number(latest["Close"])
    ema50 = get_number(latest["EMA50"])
    ema200 = get_number(latest["EMA200"])
    rsi = get_number(latest["RSI"])

    if price > ema50 > ema200:
        trend = "Bullish"
    elif price < ema50 < ema200:
        trend = "Bearish"
    else:
        trend = "Mixed"

    return trend, price, ema50, ema200, rsi


def get_volume_analysis(data, window=20):
    volume = data["Volume"].squeeze()

    current_volume = float(volume.iloc[-1])
    avg_volume = float(volume.tail(window).mean())
    volume_ratio = current_volume / avg_volume if avg_volume > 0 else 0

    if volume_ratio >= 2:
        volume_signal = "Very High"
    elif volume_ratio >= 1.3:
        volume_signal = "High"
    elif volume_ratio >= 0.8:
        volume_signal = "Normal"
    else:
        volume_signal = "Low"

    return current_volume, avg_volume, volume_ratio, volume_signal


def get_atr_like_range(data, period=14):
    high = data["High"].squeeze()
    low = data["Low"].squeeze()
    close = data["Close"].squeeze()

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()

    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(period).mean().iloc[-1]

    return float(atr)


def find_swing_points(data, lookback=150):
    recent = data.tail(lookback).copy()

    lows = recent["Low"].squeeze()
    highs = recent["High"].squeeze()

    swing_lows = []
    swing_highs = []

    for i in range(2, len(recent) - 2):
        low = float(lows.iloc[i])
        high = float(highs.iloc[i])

        if (
            low < lows.iloc[i - 1]
            and low < lows.iloc[i - 2]
            and low < lows.iloc[i + 1]
            and low < lows.iloc[i + 2]
        ):
            swing_lows.append(low)

        if (
            high > highs.iloc[i - 1]
            and high > highs.iloc[i - 2]
            and high > highs.iloc[i + 1]
            and high > highs.iloc[i + 2]
        ):
            swing_highs.append(high)

    return swing_lows, swing_highs


def cluster_levels(levels, tolerance):
    if not levels:
        return []

    levels = sorted(levels)
    clusters = []
    current_cluster = [levels[0]]

    for level in levels[1:]:
        cluster_avg = sum(current_cluster) / len(current_cluster)

        if abs(level - cluster_avg) <= tolerance:
            current_cluster.append(level)
        else:
            clusters.append(current_cluster)
            current_cluster = [level]

    clusters.append(current_cluster)

    clustered = []

    for cluster in clusters:
        clustered.append({
            "center": sum(cluster) / len(cluster),
            "low": min(cluster),
            "high": max(cluster),
            "strength": len(cluster)
        })

    return clustered


def find_support_resistance_zones(data, lookback=150):
    close = data["Close"].squeeze()
    price = float(close.iloc[-1])

    atr = get_atr_like_range(data)
    tolerance = atr * 0.75

    swing_lows, swing_highs = find_swing_points(data, lookback=lookback)

    support_clusters = cluster_levels(swing_lows, tolerance)
    resistance_clusters = cluster_levels(swing_highs, tolerance)

    supports_below = [z for z in support_clusters if z["center"] < price]
    resistances_above = [z for z in resistance_clusters if z["center"] > price]

    if supports_below:
        support_zone = sorted(
            supports_below,
            key=lambda z: (z["strength"], -abs(price - z["center"])),
            reverse=True
        )[0]
    else:
        recent_low = float(data["Low"].squeeze().tail(lookback).min())
        support_zone = {"center": recent_low, "low": recent_low, "high": recent_low, "strength": 1}

    if resistances_above:
        resistance_zone = sorted(
            resistances_above,
            key=lambda z: (z["strength"], -abs(price - z["center"])),
            reverse=True
        )[0]
    else:
        recent_high = float(data["High"].squeeze().tail(lookback).max())
        resistance_zone = {"center": recent_high, "low": recent_high, "high": recent_high, "strength": 1}

    return support_zone, resistance_zone, atr


def calculate_trade_plan(support_zone, resistance_zone, direction):
    support = support_zone["center"]
    resistance = resistance_zone["center"]
    range_size = resistance - support

    if direction == "BUY_PULLBACK":
        entry = support_zone["high"]
        stop_loss = support_zone["low"] * 0.98
        target = resistance
        risk = entry - stop_loss
        reward = target - entry

    elif direction == "BUY_BREAKOUT":
        entry = resistance_zone["high"]
        stop_loss = resistance_zone["low"] * 0.98
        target = resistance + range_size
        risk = entry - stop_loss
        reward = target - entry

    elif direction == "SHORT_RALLY":
        entry = resistance_zone["low"]
        stop_loss = resistance_zone["high"] * 1.02
        target = support
        risk = stop_loss - entry
        reward = entry - target

    elif direction == "SELL_BREAKDOWN":
        entry = support_zone["low"]
        stop_loss = support_zone["high"] * 1.02
        target = support - range_size
        risk = stop_loss - entry
        reward = entry - target

    else:
        return "N/A", "N/A", "N/A", "N/A", 0

    rr = reward / risk if risk > 0 else 0

    return f"{entry:.4f}", f"{stop_loss:.4f}", f"{target:.4f}", f"{rr:.2f}:1", rr


def classify_market_state(daily_trend, h4_trend, price, support_zone, resistance_zone):
    support_low = support_zone["low"]
    support_high = support_zone["high"]
    resistance_low = resistance_zone["low"]
    resistance_high = resistance_zone["high"]

    near_support = support_low <= price <= support_high * 1.01
    near_resistance = resistance_low * 0.99 <= price <= resistance_high
    above_resistance = price > resistance_high
    below_support = price < support_low

    if daily_trend == "Bullish" and h4_trend == "Bullish":
        if above_resistance:
            return "UPTREND BREAKOUT"
        if near_resistance:
            return "BREAKOUT WATCH"
        if near_support:
            return "PULLBACK BUY ZONE"
        return "UPTREND"

    if daily_trend == "Bearish" and h4_trend == "Bearish":
        if below_support:
            return "DOWNTREND BREAKDOWN"
        if near_support:
            return "BREAKDOWN WATCH"
        if near_resistance:
            return "RALLY SHORT ZONE"
        return "DOWNTREND"

    return "RANGE / MIXED"


def choose_status_action(market_state, volume_signal):
    strong_volume = volume_signal in ["High", "Very High"]

    if market_state == "PULLBACK BUY ZONE":
        return "READY", "BUY NOW", "BUY_PULLBACK"

    if market_state == "BREAKOUT WATCH":
        return "WATCHLIST", "WAIT FOR BREAKOUT", "BUY_BREAKOUT"

    if market_state == "UPTREND BREAKOUT":
        if strong_volume:
            return "READY", "BUY BREAKOUT", "BUY_BREAKOUT"
        return "WATCHLIST", "BREAKOUT NEEDS VOLUME", "BUY_BREAKOUT"

    if market_state == "UPTREND":
        return "WATCHLIST", "WAIT FOR PULLBACK", "BUY_PULLBACK"

    if market_state == "RALLY SHORT ZONE":
        return "READY", "SHORT NOW", "SHORT_RALLY"

    if market_state == "BREAKDOWN WATCH":
        return "WATCHLIST", "WAIT FOR BREAKDOWN", "SELL_BREAKDOWN"

    if market_state == "DOWNTREND BREAKDOWN":
        if strong_volume:
            return "READY", "SHORT BREAKDOWN", "SELL_BREAKDOWN"
        return "WATCHLIST", "BREAKDOWN NEEDS VOLUME", "SELL_BREAKDOWN"

    if market_state == "DOWNTREND":
        return "WATCHLIST", "WAIT FOR RALLY", "SHORT_RALLY"

    return "AVOID", "NO TRADE", "NONE"


def get_status_icon(status):
    if status == "READY":
        return "🟢"
    elif status == "WATCHLIST":
        return "🟡"
    return "🔴"


def get_next_trigger(result):
    action = result["Action"]
    market_state = result["Market State"]

    if "BREAKOUT" in action:
        return f"Wait for price to break above the 4H resistance zone: {result['4H Resistance Zone']}."

    if "BREAKDOWN" in action:
        return f"Wait for price to break below the 4H support zone: {result['4H Support Zone']}."

    if "RALLY" in action or "SHORT" in action:
        return f"Wait for price to rally into the 4H resistance zone: {result['4H Resistance Zone']}."

    if "PULLBACK" in action or "BUY" in action:
        return f"Wait for price to pull back into the 4H support zone: {result['4H Support Zone']}."

    if market_state == "RANGE / MIXED":
        return "No clear trigger. Daily and 4H trends are not aligned."

    return "Monitor price action near support and resistance zones."


def create_chart(symbol, support_zone=None, resistance_zone=None, entry=None, stop_loss=None, target=None):
    data = yf.download(symbol, period="6mo", interval="1d", auto_adjust=True, progress=False)

    if data.empty:
        return None

    data = add_indicators(data)

    fig = go.Figure()

    fig.add_trace(go.Candlestick(
        x=data.index,
        open=data["Open"].squeeze(),
        high=data["High"].squeeze(),
        low=data["Low"].squeeze(),
        close=data["Close"].squeeze(),
        name="Price"
    ))

    fig.add_trace(go.Scatter(x=data.index, y=data["EMA50"], mode="lines", name="EMA50"))
    fig.add_trace(go.Scatter(x=data.index, y=data["EMA200"], mode="lines", name="EMA200"))

    x0 = data.index[0]
    x1 = data.index[-1]

    if support_zone:
        fig.add_shape(
            type="rect",
            x0=x0,
            x1=x1,
            y0=support_zone["low"],
            y1=support_zone["high"],
            fillcolor="green",
            opacity=0.12,
            line_width=0
        )

    if resistance_zone:
        fig.add_shape(
            type="rect",
            x0=x0,
            x1=x1,
            y0=resistance_zone["low"],
            y1=resistance_zone["high"],
            fillcolor="red",
            opacity=0.12,
            line_width=0
        )

    for name, value in [("Entry", entry), ("Stop Loss", stop_loss), ("Target", target)]:
        try:
            level = float(value)
            fig.add_hline(
                y=level,
                line_dash="dash",
                annotation_text=name,
                annotation_position="top left"
            )
        except Exception:
            pass

    fig.update_layout(
        title=f"{symbol.upper()} Price Chart",
        height=580,
        xaxis_rangeslider_visible=False,
        margin=dict(l=20, r=20, t=50, b=20)
    )

    return fig


def analyze_full_symbol(symbol):
    daily = yf.download(symbol, period="1y", interval="1d", auto_adjust=True, progress=False)
    h4 = yf.download(symbol, period="1y", interval="4h", auto_adjust=True, progress=False)

    if daily.empty or h4.empty:
        return None

    daily = add_indicators(daily)
    h4 = add_indicators(h4)

    daily_trend, daily_price, daily_ema50, daily_ema200, daily_rsi = get_trend(daily)
    h4_trend, h4_price, h4_ema50, h4_ema200, h4_rsi = get_trend(h4)

    daily_support_zone, daily_resistance_zone, daily_atr = find_support_resistance_zones(daily)
    h4_support_zone, h4_resistance_zone, h4_atr = find_support_resistance_zones(h4)

    current_volume, avg_volume, volume_ratio, volume_signal = get_volume_analysis(h4)

    market_state = classify_market_state(
        daily_trend,
        h4_trend,
        h4_price,
        h4_support_zone,
        h4_resistance_zone
    )

    status, action, direction = choose_status_action(market_state, volume_signal)

    entry, stop_loss, target, risk_reward, rr_value = calculate_trade_plan(
        h4_support_zone,
        h4_resistance_zone,
        direction
    )

    confidence = 50

    if daily_trend == h4_trend and daily_trend != "Mixed":
        confidence += 25

    if 40 <= h4_rsi <= 60:
        confidence += 10
    elif h4_rsi > 70 or h4_rsi < 30:
        confidence -= 10

    if h4_support_zone["strength"] >= 2:
        confidence += 5

    if h4_resistance_zone["strength"] >= 2:
        confidence += 5

    if volume_signal == "Very High":
        confidence += 10
    elif volume_signal == "High":
        confidence += 5
    elif volume_signal == "Low":
        confidence -= 5

    if rr_value >= 3:
        confidence += 15
    elif rr_value >= 2:
        confidence += 10
    elif rr_value > 0:
        confidence -= 15

    confidence = max(0, min(100, confidence))

    if status == "READY" and rr_value < 2:
        status = "WATCHLIST"

        if "BREAKOUT" in action:
            action = "WAIT FOR BREAKOUT"
        elif "SHORT" in action:
            action = "WAIT FOR RALLY"
        elif "BUY" in action:
            action = "WAIT FOR PULLBACK"

        reason = f"Setup forming, but risk/reward is low ({rr_value:.2f}:1)."
    elif status == "WATCHLIST":
        reason = f"Setup not ready yet. {action.lower()}."
    elif status == "READY":
        reason = f"Setup ready. {action.lower()}."
    else:
        reason = "Daily and 4H trends are mixed."

    result = {
        "Symbol": symbol.upper(),
        "Status": status,
        "Action": action,
        "Market State": market_state,
        "Confidence %": confidence,
        "Reason": reason,

        "Daily Trend": daily_trend,
        "Daily Price": round(daily_price, 4),
        "Daily EMA50": round(daily_ema50, 4),
        "Daily EMA200": round(daily_ema200, 4),
        "Daily RSI": round(daily_rsi, 2),
        "Daily Support Zone": f"{daily_support_zone['low']:.4f}-{daily_support_zone['high']:.4f}",
        "Daily Resistance Zone": f"{daily_resistance_zone['low']:.4f}-{daily_resistance_zone['high']:.4f}",
        "Daily ATR": round(daily_atr, 4),

        "4H Trend": h4_trend,
        "4H Price": round(h4_price, 4),
        "4H EMA50": round(h4_ema50, 4),
        "4H EMA200": round(h4_ema200, 4),
        "4H RSI": round(h4_rsi, 2),
        "4H Support Zone": f"{h4_support_zone['low']:.4f}-{h4_support_zone['high']:.4f}",
        "4H Resistance Zone": f"{h4_resistance_zone['low']:.4f}-{h4_resistance_zone['high']:.4f}",
        "4H ATR": round(h4_atr, 4),

        "Volume": round(current_volume, 0),
        "Avg Volume": round(avg_volume, 0),
        "Volume Ratio": round(volume_ratio, 2),
        "Volume Signal": volume_signal,

        "Entry": entry,
        "Stop Loss": stop_loss,
        "Target": target,
        "R/R": risk_reward,

        "4H Support Object": h4_support_zone,
        "4H Resistance Object": h4_resistance_zone
    }

    result["Next Trigger"] = get_next_trigger(result)

    return result


st.header("🔍 Full Symbol Analysis")

if "selected_symbol" not in st.session_state:
    st.session_state["selected_symbol"] = watchlist_symbols[0] if watchlist_symbols else "MSFT"

selected_from_scanner = st.selectbox(
    "Analyze symbol from scanner results",
    options=scanner_symbols_for_select,
    index=0
)

if st.button("Analyze Selected Symbol"):
    st.session_state["selected_symbol"] = selected_from_scanner
    st.session_state["run_analysis"] = True
    st.rerun()

symbol = st.text_input(
    "Enter Yahoo Finance symbol",
    value=st.session_state["selected_symbol"],
    help="Examples: AAPL, MSFT, NVDA, SPY, QQQ, BTC-USD, ETH-USD, EURUSD=X, GBPUSD=X"
)

analyze_button = st.button("Analyze Symbol")

run_analysis = analyze_button or st.session_state.get("run_analysis", False)

if run_analysis:
    st.session_state["run_analysis"] = False
    st.session_state["selected_symbol"] = symbol.strip().upper()

    result = analyze_full_symbol(symbol.strip())

    if result is None:
        st.error("No data found. Check the ticker symbol.")

    else:
        st.success(f"Full analysis complete for {result['Symbol']}")

        st.subheader("🎯 Recommendation")

        icon = get_status_icon(result["Status"])

        r1, r2, r3, r4, r5, r6 = st.columns(6)

        r1.metric("Status", f"{icon} {result['Status']}")
        r2.metric("Action", result["Action"])
        r3.metric("Confidence", f"{result['Confidence %']}%")
        r4.metric("Market State", result["Market State"])
        r5.metric("Daily Trend", result["Daily Trend"])
        r6.metric("4H Trend", result["4H Trend"])

        st.info(f"Next Trigger: {result['Next Trigger']}")
        st.write(f"**Reason:** {result['Reason']}")

        st.subheader("📌 Trade Plan")

        t1, t2, t3, t4 = st.columns(4)

        t1.metric("Entry", result["Entry"])
        t2.metric("Stop Loss", result["Stop Loss"])
        t3.metric("Target", result["Target"])
        t4.metric("Risk / Reward", result["R/R"])

        st.subheader("📊 Price Chart")

        chart = create_chart(
            symbol.strip(),
            result["4H Support Object"],
            result["4H Resistance Object"],
            result["Entry"],
            result["Stop Loss"],
            result["Target"]
        )

        if chart:
            st.plotly_chart(chart, use_container_width=True)

        st.subheader("📋 Detailed Analysis")

        daily_col, h4_col = st.columns(2)

        with daily_col:
            st.markdown("### Daily Analysis")

            d1, d2 = st.columns(2)
            d1.metric("Trend", result["Daily Trend"])
            d2.metric("Price", result["Daily Price"])

            d3, d4 = st.columns(2)
            d3.metric("EMA50", result["Daily EMA50"])
            d4.metric("EMA200", result["Daily EMA200"])

            d5, d6 = st.columns(2)
            d5.metric("RSI", result["Daily RSI"])
            d6.metric("ATR", result["Daily ATR"])

            st.metric("Support Zone", result["Daily Support Zone"])
            st.metric("Resistance Zone", result["Daily Resistance Zone"])

        with h4_col:
            st.markdown("### 4H Analysis")

            h1, h2 = st.columns(2)
            h1.metric("Trend", result["4H Trend"])
            h2.metric("Price", result["4H Price"])

            h3, h4 = st.columns(2)
            h3.metric("EMA50", result["4H EMA50"])
            h4.metric("EMA200", result["4H EMA200"])

            h5, h6 = st.columns(2)
            h5.metric("RSI", result["4H RSI"])
            h6.metric("ATR", result["4H ATR"])

            st.metric("Support Zone", result["4H Support Zone"])
            st.metric("Resistance Zone", result["4H Resistance Zone"])

        st.subheader("📊 Volume Analysis")

        v1, v2, v3, v4 = st.columns(4)

        v1.metric("Current Volume", result["Volume"])
        v2.metric("Average Volume", result["Avg Volume"])
        v3.metric("Volume Ratio", result["Volume Ratio"])
        v4.metric("Volume Signal", result["Volume Signal"])

        with st.expander("Show Full Raw Analysis"):
            clean_result = result.copy()
            clean_result.pop("4H Support Object", None)
            clean_result.pop("4H Resistance Object", None)

            result_df = pd.DataFrame([clean_result])
            st.dataframe(result_df, use_container_width=True)


st.divider()

if not os.path.exists(RESULTS_FILE):
    st.error("scanner_results.csv not found. Click Refresh Scanner Data first.")
    st.stop()

df = pd.read_csv(RESULTS_FILE)

df["Rank"] = df["Confidence %"].rank(
    ascending=False,
    method="dense"
).astype(int)

df = df.sort_values(by=["Rank", "Status"], ascending=[True, False])


def style_rows(row):
    if row["Status"] == "READY":
        return ["background-color: #d4edda"] * len(row)
    elif row["Status"] == "WATCHLIST":
        return ["background-color: #fff3cd"] * len(row)
    elif row["Status"] == "AVOID":
        return ["background-color: #f8d7da"] * len(row)
    return [""] * len(row)


st.subheader("🚨 Ready Setups")

ready_df = df[df["Status"] == "READY"]

if ready_df.empty:
    st.info("No READY setups right now. Focus on WATCHLIST opportunities.")
else:
    st.dataframe(
        ready_df.style.apply(style_rows, axis=1),
        use_container_width=True
    )

st.subheader("Scanner Results")

st.dataframe(
    df.style.apply(style_rows, axis=1),
    use_container_width=True
)

st.subheader("Top Opportunities")

top_df = df.sort_values(by="Confidence %", ascending=False).head(5)

st.dataframe(
    top_df[[
        "Rank", "Symbol", "Status", "Action", "Daily Trend",
        "4H Trend", "Confidence %", "Market State",
        "Entry", "Stop Loss", "Target", "R/R", "Reason"
    ]].style.apply(style_rows, axis=1),
    use_container_width=True
)

st.subheader("Summary")

s1, s2, s3, s4 = st.columns(4)

s1.metric("Total Assets", len(df))
s2.metric("Ready", len(df[df["Status"] == "READY"]))
s3.metric("Watchlist", len(df[df["Status"] == "WATCHLIST"]))
s4.metric("Avoid", len(df[df["Status"] == "AVOID"]))