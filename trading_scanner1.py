import yfinance as yf
import pandas as pd
from ta.trend import EMAIndicator
from ta.momentum import RSIIndicator

PERIOD = "1y"
OUTPUT_FILE = "scanner_results.csv"


def get_number(value):
    if hasattr(value, "iloc"):
        return float(value.iloc[0])
    return float(value)


def download_data(symbol, interval):
    return yf.download(symbol, period=PERIOD, interval=interval, auto_adjust=True, progress=False)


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

        if low < lows.iloc[i - 1] and low < lows.iloc[i - 2] and low < lows.iloc[i + 1] and low < lows.iloc[i + 2]:
            swing_lows.append(low)

        if high > highs.iloc[i - 1] and high > highs.iloc[i - 2] and high > highs.iloc[i + 1] and high > highs.iloc[i + 2]:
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


def analyze_symbol(symbol):
    daily = download_data(symbol, "1d")
    four_hour = download_data(symbol, "4h")

    if daily.empty or four_hour.empty:
        return {"Symbol": symbol, "Status": "AVOID", "Action": "NO DATA", "Reason": "Could not download data."}

    daily = add_indicators(daily)
    four_hour = add_indicators(four_hour)

    daily_trend, _, _, _, _ = get_trend(daily)
    h4_trend, h4_price, _, _, h4_rsi = get_trend(four_hour)

    support_zone, resistance_zone, atr = find_support_resistance_zones(four_hour)
    current_volume, avg_volume, volume_ratio, volume_signal = get_volume_analysis(four_hour)

    market_state = classify_market_state(daily_trend, h4_trend, h4_price, support_zone, resistance_zone)

    status, action, direction = choose_status_action(market_state, volume_signal)

    entry, stop_loss, target, risk_reward, rr_value = calculate_trade_plan(
        support_zone,
        resistance_zone,
        direction,
    )

    confidence = 50

    if daily_trend == h4_trend and daily_trend != "Mixed":
        confidence += 25

    if 40 <= h4_rsi <= 60:
        confidence += 10
    elif h4_rsi > 70 or h4_rsi < 30:
        confidence -= 10

    if support_zone["strength"] >= 2:
        confidence += 5

    if resistance_zone["strength"] >= 2:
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
        action = action.replace("NOW", "WAIT")
        reason = f"Setup forming, but risk/reward is low ({rr_value:.2f}:1)."
    elif status == "WATCHLIST":
        reason = f"Setup not ready yet. {action.lower()}."
    elif status == "READY":
        reason = f"Setup ready. {action.lower()}."
    else:
        reason = "Daily and 4H trends are mixed."

    support_text = f"{support_zone['low']:.4f}-{support_zone['high']:.4f}"
    resistance_text = f"{resistance_zone['low']:.4f}-{resistance_zone['high']:.4f}"

    return {
        "Symbol": symbol,
        "Daily Trend": daily_trend,
        "4H Trend": h4_trend,
        "Market State": market_state,
        "Status": status,
        "Action": action,
        "4H Price": round(h4_price, 4),
        "4H RSI": round(h4_rsi, 2),
        "Volume": round(current_volume, 0),
        "Avg Vol": round(avg_volume, 0),
        "Vol Ratio": round(volume_ratio, 2),
        "Vol Signal": volume_signal,
        "Support Zone": support_text,
        "Support Strength": support_zone["strength"],
        "Resistance Zone": resistance_text,
        "Resistance Strength": resistance_zone["strength"],
        "Confidence %": confidence,
        "Entry": entry,
        "Stop Loss": stop_loss,
        "Target": target,
        "R/R": risk_reward,
        "Reason": reason,
    }


WATCHLIST_FILE = "watchlist.csv"


def load_symbols():
    watchlist_df = pd.read_csv(WATCHLIST_FILE)

    symbols = (
        watchlist_df["Symbol"]
        .dropna()
        .astype(str)
        .str.strip()
        .tolist()
    )

    return symbols


symbols = load_symbols()

results = [analyze_symbol(symbol) for symbol in symbols]
df = pd.DataFrame(results)

df = df.sort_values(
    by=["Status", "Confidence %"],
    ascending=[False, False]
)

print("\n===== TRADING SCANNER V7.3 RESULTS =====")
print(df.to_string(index=False))

df.to_csv(OUTPUT_FILE, index=False)
print(f"\nResults saved to: {OUTPUT_FILE}")