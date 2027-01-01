import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ---------- settings ----------
TOP_N = 25
BARS = 365                                      # candles shown
PCT_WINDOW = 100                                # lookback for ADX percentile
EMAS = {33: "tab:blue", 50: "tab:orange", 200: "tab:red", 350: "tab:purple"}
K_LENGTHS = [9, 14, 21, 28, 35, 42, 49, 56]     # KDJ K ribbon
K_SMOOTH = 3
K_LINES = [20, 50, 80]
DI_LENGTHS = [9, 14, 21, 28, 35, 42, 49, 56]    # +DI ribbon
DI_LINES = [20, 25]
PVT_LENGTHS = [7, 10, 14, 20, 30, 40, 50]

# stablecoins, cash-like funds, wrapped and staked copies
EXCLUDE = {"USDT", "USDC", "USDS", "USDE", "DAI", "FDUSD", "PYUSD", "TUSD", "USD1",
           "USDD", "USDG", "RLUSD", "USDF", "USDTB", "BUIDL", "USYC", "USDY", "OUSG",
           "SUSDE", "SUSDS", "WBTC", "WETH", "WBETH", "STETH", "WSTETH", "WEETH",
           "CBBTC", "BSC-USD", "RETH", "LBTC", "SOLVBTC", "JITOSOL", "BNSOL", "WBT",
           "FIGR_HELOC", "EURSAFO"}                     # tokenized loans and funds
# Yahoo symbols that differ from SYMBOL-USD
YAHOO = {"HYPE": "HYPE32196-USD", "SUI": "SUI20947-USD", "UNI": "UNI7083-USD",
         "TON": "TON11419-USD", "PEPE": "PEPE24478-USD", "TAO": "TAO22974-USD"}


# ---------- token list and data ----------
def top_coins():
    params = {"vs_currency": "usd", "order": "market_cap_desc", "per_page": 100, "page": 1}
    for attempt in range(4):
        r = requests.get("https://api.coingecko.com/api/v3/coins/markets",
                         params=params, timeout=30)
        if r.ok:
            break
        time.sleep(20 * (attempt + 1))          # rate limited: wait and retry
    r.raise_for_status()
    coins = []
    for c in r.json():
        symbol, price = c["symbol"].upper(), c["current_price"]
        if not price:
            continue
        pegged = 0.98 <= price <= 1.02 and abs(c.get("price_change_percentage_24h") or 0) < 0.5
        if symbol in EXCLUDE or "USD" in symbol or pegged:
            continue
        coins.append((symbol, price))
    return coins


def history(ticker, price):
    """Yahoo history, only if its last price matches CoinGecko (right coin)."""
    d = yf.Ticker(ticker).history(period="max", interval="1d")
    if len(d) < 60 or abs(d.Close.iloc[-1] / price - 1) > 0.15:
        return None
    return d                                    # keeps today's live candle


def binance_days(symbol, ticker, limit=15):
    r = requests.get("https://data-api.binance.vision/api/v3/klines",
                     params={"symbol": f"{symbol}USDT", "interval": "1d", "limit": limit}, timeout=15)
    r.raise_for_status()
    rows = r.json()
    df = pd.DataFrame([[float(x[i]) for i in (1, 2, 3, 4, 7)] for x in rows],
                      columns=["Open", "High", "Low", "Close", "Volume"])
    df.index = pd.to_datetime([x[0] for x in rows], unit="ms", utc=True)
    return df


def hourly_days(symbol, ticker):
    """Build daily candles from Yahoo hourly data (for coins not on Binance)."""
    h = yf.Ticker(ticker).history(period="7d", interval="1h")
    h.index = pd.to_datetime(h.index, utc=True)
    g = h.resample("1D")
    df = g.agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
    full = (g.Close.count() >= 23) | (df.index == pd.Timestamp.now(tz="UTC").normalize())
    return df[full & df.Close.notna()]          # full days, plus today so far


def add_live(symbol, ticker, d):
    """Refresh today's live candle and add any day Yahoo is missing."""
    d = d[["Open", "High", "Low", "Close", "Volume"]].copy()
    d.index = pd.to_datetime(d.index, utc=True).normalize()
    d = d[~d.index.duplicated(keep="last")]
    today = pd.Timestamp.now(tz="UTC").normalize()
    for source in (binance_days, hourly_days):
        try:
            new = source(symbol, ticker)
            both = new.index.intersection(d.index[d.index < today])
            if len(both) and abs(new.Close[both[-1]] / d.Close[both[-1]] - 1) > 0.05:
                continue                        # a different coin
            last_closed = d.index[d.index < today][-1]
            add = new[((new.index > last_closed) | (new.index == today))
                      & (new.index <= today)].copy()
            if add.empty:
                continue
            if len(both):                       # match Yahoo's volume scale
                ratio = (d.Volume[both] / new.Volume[both].replace(0, np.nan)).median()
                add["Volume"] *= ratio
            add["Volume"] = add["Volume"].where(add["Volume"] > 0, d.Volume.tail(20).median())
            d = pd.concat([d[~d.index.isin(add.index)], add]).sort_index()
            if today in add.index:
                break
        except Exception as e:
            print(f"{symbol} {source.__name__}: {e}")
    return d


def yahoo_daily(symbol, price):
    """Try the known ticker, then Yahoo search for the numbered one."""
    ticker = YAHOO.get(symbol, f"{symbol}-USD")
    d = history(ticker, price)
    if d is not None:
        return ticker, d
    for q in yf.Search(f"{symbol} USD", max_results=10).quotes:
        ticker = q.get("symbol", "")
        if ticker.startswith(symbol) and ticker.endswith("-USD"):
            d = history(ticker, price)
            if d is not None:
                return ticker, d
    return None, None


def fetch(coin):
    symbol, price = coin
    ticker, d = None, None
    for attempt in range(3):                    # Yahoo sometimes fails once
        try:
            ticker, d = yahoo_daily(symbol, price)
        except Exception as e:
            print(f"{symbol} Yahoo: {e}")
        if d is not None:
            break
        time.sleep(2 * (attempt + 1))
    try:
        if d is not None:
            d = add_live(symbol, ticker, d)
        else:                                   # backup: Binance history
            b = binance_days(symbol, None, limit=1000)
            if len(b) >= 60 and abs(b.Close.iloc[-1] / price - 1) <= 0.15:
                d = b
        if d is not None:
            print(f"{symbol}: last candle {d.index[-1]:%Y-%m-%d}")
    except Exception as e:
        print(f"{symbol} Binance: {e}")
    return symbol, d


# ---------- rules from the Colab script ----------
def wilder(s, n):
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def true_range(d):
    pc = d.Close.shift()
    return pd.concat([d.High - d.Low, (d.High - pc).abs(), (d.Low - pc).abs()], axis=1).max(axis=1)


def di(d, n):
    up, dn = d.High.diff(), -d.Low.diff()
    pdm = up.where((up > dn) & (up > 0), 0)
    mdm = dn.where((dn > up) & (dn > 0), 0)
    atr = wilder(true_range(d), n)
    return 100 * wilder(pdm, n) / atr, 100 * wilder(mdm, n) / atr


def adx(d, n=14):
    p, m = di(d, n)
    return wilder(100 * (p - m).abs() / (p + m), n)


def pvt_score(d):
    flow = d.Volume * d.Close.pct_change()
    scores = []
    for n in PVT_LENGTHS:
        pct = 100 * flow.rolling(n).sum() / d.Volume.rolling(n).sum()
        peak = pct.abs().rolling(100, min_periods=30).max()
        scores.append(10 * pct / peak)
    return pd.concat(scores, axis=1).mean(axis=1, skipna=False)


def k_ribbon(d):
    out = {}
    for n in K_LENGTHS:
        low = d.Low.rolling(n).min()
        high = d.High.rolling(n).max()
        rsv = 100 * (d.Close - low) / (high - low).replace(0, np.nan)
        rsv = rsv.iloc[n - 1:].fillna(50)
        # K = (prev K * (SMOOTH-1) + RSV) / SMOOTH, seeded at 50
        seeded = np.concatenate([[50.0], rsv.to_numpy()])
        k = pd.Series(seeded).ewm(alpha=1 / K_SMOOTH, adjust=False).mean()
        out[n] = pd.Series(k.to_numpy()[1:], index=rsv.index)
    return pd.DataFrame(out, index=d.index)


def ribbon(ax, df, up_color, down_color, cmap):
    for n, c in zip(df.columns, cmap(np.linspace(0.05, 0.9, df.shape[1]))):
        ax.plot(df[n], color=c, lw=0.8)
    fast, slow = df.iloc[:, 0], df.iloc[:, -1]
    ax.fill_between(df.index, fast, slow, where=fast >= slow, color=up_color, alpha=0.25, interpolate=True)
    ax.fill_between(df.index, fast, slow, where=fast < slow, color=down_color, alpha=0.25, interpolate=True)


def chart(name, d):
    pct = (adx(d).rolling(PCT_WINDOW, min_periods=30).rank(pct=True) * 100).tail(BARS)
    k = k_ribbon(d).tail(BARS)
    pdi = pd.DataFrame({n: di(d, n)[0] for n in DI_LENGTHS}).tail(BARS)
    score = pvt_score(d).tail(BARS)
    close = d.Close.tail(BARS)
    emas = {n: d.Close.ewm(span=n, adjust=False, min_periods=n).mean() for n in EMAS}

    fig, axes = plt.subplots(5, 1, figsize=(11, 15), sharex=True,
                             height_ratios=[2.5, 1, 1.8, 1.3, 1.1])
    ax1, ax2, ax3, ax4, ax5 = axes

    ax1.plot(close, color="black", lw=1.1, label="Price")
    for n, c in EMAS.items():
        ax1.plot(emas[n].tail(BARS), color=c, lw=0.9, label=f"EMA {n}")
    ax1.legend(ncol=5, fontsize=8)
    ax1.set_title(f"{name}  |  ADX pct {pct.iloc[-1]:.0f}%  |  K9 {k[9].iloc[-1]:.0f}"
                  f"  |  +DI {pdi[14].iloc[-1]:.0f}  |  PVT {score.iloc[-1]:+.1f}"
                  f"  |  {close.index[-1]:%Y-%m-%d} live", fontsize=11)

    ax2.plot(pct, color="tab:orange", lw=1)
    for y in (20, 80):
        ax2.axhline(y, ls="--", lw=0.8, color="gray")
    ax2.set_ylim(0, 100)

    colors = plt.cm.turbo(np.linspace(1, 0, len(K_LENGTHS)))   # dark red -> dark purple
    for n, c in zip(K_LENGTHS, colors):
        ax3.plot(k[n], color=c, lw=1, label=f"K{n}")
    fast, slow = k[K_LENGTHS[0]], k[K_LENGTHS[-1]]
    for mask, c in ((fast >= slow, "green"), (fast < slow, "red")):
        ax3.fill_between(k.index, fast, slow, where=mask, color=c, alpha=0.15, interpolate=True)
    for y in K_LINES:
        ax3.axhline(y, ls="--", lw=0.8, color="gray")
    ax3.set_ylim(0, 100)
    ax3.legend(ncol=len(K_LENGTHS), fontsize=7, loc="upper left")
    ribbon(ax4, pdi, "green", "red", plt.cm.turbo)
    for y in DI_LINES:
        ax4.axhline(y, ls="--", lw=0.9, color="gray")

    bull, bear = pdi[9] >= pdi[56], pdi[9] < pdi[56]
    for mask, c in ((bull, "green"), (bear, "red")):
        ax1.fill_between(pdi.index, 0, 1, where=mask, step="mid", color=c, alpha=0.12,
                         lw=0, transform=ax1.get_xaxis_transform())

    ax5.plot(score, color="black", lw=0.9)
    ax5.fill_between(score.index, score, 0, where=score >= 0, color="green", alpha=0.35, interpolate=True)
    ax5.fill_between(score.index, score, 0, where=score < 0, color="red", alpha=0.35, interpolate=True)
    ax5.axhline(0, lw=0.8, color="gray")
    ax5.set_ylim(-10, 10)

    for ax, label in zip(axes, ["Price", "ADX pct", "KDJ K", "+DI", "PVT score"]):
        ax.set_ylabel(label)

    fig.tight_layout()
    path = f"{name}.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)

    last = d.Close.iloc[-1]
    ema200 = emas[200].iloc[-1]
    return path, {"green": bool(bull.iloc[-1]),
                  "ema33": bool(last > emas[33].iloc[-1]),
                  "ema200": None if pd.isna(ema200) else bool(last > ema200)}


# ---------- Telegram ----------
def telegram(method, **kwargs):
    url = f"https://api.telegram.org/bot{os.environ['TELEGRAM_BOT_TOKEN']}/{method}"
    r = requests.post(url, timeout=120, **kwargs)
    if not r.ok:
        raise RuntimeError(f"Telegram {r.status_code}: {r.text}")


def send_charts(paths, chat_id):
    for i in range(0, len(paths), 10):
        batch = paths[i:i + 10]
        files = {f"p{n}": open(p, "rb") for n, p in enumerate(batch)}
        try:
            if len(batch) == 1:
                telegram("sendPhoto", data={"chat_id": chat_id}, files={"photo": files["p0"]})
            else:
                media = [{"type": "photo", "media": f"attach://{k}"} for k in files]
                telegram("sendMediaGroup",
                         data={"chat_id": chat_id, "media": json.dumps(media)}, files=files)
        finally:
            for f in files.values():
                f.close()
        time.sleep(5)


def line(label, names, total):
    n = f"{len(names)}/{total}"
    n = n if label == "Green" else f"({n})"
    return f"{label} {n}: {', '.join(names) or 'none'}"


def main():
    chat_id = os.environ["TELEGRAM_CHAT_ID"]
    coins = top_coins()[:TOP_N + 15]            # spares in case some have no data
    with ThreadPoolExecutor(max_workers=5) as ex:
        results = list(ex.map(fetch, coins))

    found = [(s, d) for s, d in results if d is not None][:TOP_N]
    if not found:
        raise SystemExit("No data for any token")
    last_used = [s for s, _ in results].index(found[-1][0])
    skipped = [s for s, d in results[:last_used] if d is None]

    paths, states = [], {}
    for name, d in found:                       # matplotlib: one at a time
        path, states[name] = chart(name, d)
        paths.append(path)

    total = len(states)
    has200 = {k: v for k, v in states.items() if v["ema200"] is not None}
    newest = max(d.index[-1] for _, d in found)
    old = [s for s, d in found if d.index[-1] < newest]
    text = "\n".join([
        f"+DI scan (1d) | live candle {newest:%Y-%m-%d}, "
        f"checked {pd.Timestamp.now(tz='Asia/Dhaka'):%H:%M} BD",
        line("Green", [k for k, v in states.items() if v["green"]], total),
        line("Above EMA 33", [k for k, v in states.items() if v["ema33"]], total),
        line("Above EMA 200", [k for k, v in has200.items() if v["ema200"]], len(has200)),
    ])
    new = [k for k in states if k not in has200]
    if new:
        text += f"\nToo new for EMA 200: {', '.join(new)}"
    if skipped:
        text += f"\nNo data: {', '.join(skipped)}"

    if old:
        text += f"\nOlder data: {', '.join(old)}"

    telegram("sendMessage", data={"chat_id": chat_id, "text": text})
    send_charts(paths, chat_id)


if __name__ == "__main__":
    main()
