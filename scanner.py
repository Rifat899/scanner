import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import requests

# ---------- settings ----------
TOKENS = ["BTC", "ETH", "BNB", "SOL", "XRP", "DOGE", "ADA", "TRX", "AVAX", "LINK",
          "DOT", "LTC", "BCH", "NEAR", "UNI", "APT", "ATOM", "XLM", "ARB", "SUI"]
LENGTHS = [7, 10, 14, 21, 28]   # +DI ribbon lengths
LEVELS = [20, 30]               # two straight lines in the +DI panel
BARS = 120                      # days shown on the chart
URL = "https://data-api.binance.vision/api/v3/klines"


def fetch(token):
    try:
        params = {"symbol": f"{token}USDT", "interval": "1d", "limit": 400}
        r = requests.get(URL, params=params, timeout=15)
        r.raise_for_status()
        df = pd.DataFrame(r.json()).iloc[:, :7]
        df.columns = ["open_time", "open", "high", "low", "close", "volume", "close_time"]
        df = df[df["close_time"] < time.time() * 1000]      # closed candles only
        df = df.astype({"high": float, "low": float, "close": float})
        df.index = pd.to_datetime(df["open_time"], unit="ms")
        if len(df) < max(LENGTHS) * 3:
            raise ValueError("not enough history")
        return token, df
    except Exception as e:
        print(f"{token}: {e}")
        return token, None


def di(df, n):
    """Wilder +DI and -DI."""
    up = df["high"].diff()
    down = -df["low"].diff()
    plus = up.where((up > down) & (up > 0), 0.0)
    minus = down.where((down > up) & (down > 0), 0.0)
    prev = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev).abs(),
                    (df["low"] - prev).abs()], axis=1).max(axis=1)

    def rma(s):
        return s.ewm(alpha=1 / n, adjust=False).mean()

    atr = rma(tr)
    return 100 * rma(plus) / atr, 100 * rma(minus) / atr


def chart(token, df):
    values = {n: di(df, n) for n in LENGTHS}
    plus = pd.DataFrame({n: v[0] for n, v in values.items()}).tail(BARS)
    bull = pd.DataFrame({n: v[0] > v[1] for n, v in values.items()}).tail(BARS)
    price = df["close"].tail(BARS)
    green = bull.sum(axis=1) > len(LENGTHS) / 2             # majority of lengths

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                                   height_ratios=[2, 1])
    ax1.plot(price.index, price, color="black", lw=1.2)
    for ax in (ax1, ax2):
        half = pd.Timedelta(hours=12)
        for day, up in green.items():                       # one band per day
            ax.axvspan(day - half, day + half, color="green" if up else "red",
                       alpha=0.12, lw=0)
    for n in LENGTHS:
        ax2.plot(plus.index, plus[n], lw=1, label=str(n))
    for level in LEVELS:
        ax2.axhline(level, color="gray", ls="--", lw=1)

    state = "GREEN" if green.iloc[-1] else "RED"
    ax1.set_title(f"{token}/USDT 1d | {state} | {price.index[-1]:%Y-%m-%d}")
    ax2.set_ylabel("+DI")
    ax2.legend(ncol=len(LENGTHS), fontsize=8, loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    path = f"{token}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path, state


def telegram(method, **kwargs):
    url = f"https://api.telegram.org/bot{os.environ['TELEGRAM_BOT_TOKEN']}/{method}"
    r = requests.post(url, timeout=90, **kwargs)
    if not r.ok:
        raise RuntimeError(f"Telegram {r.status_code}: {r.text}")


def send_charts(paths, chat_id):
    for i in range(0, len(paths), 10):                      # 10 per album
        batch = paths[i:i + 10]
        files = {f"p{n}": open(p, "rb") for n, p in enumerate(batch)}
        try:
            if len(batch) == 1:                             # album needs 2+
                telegram("sendPhoto", data={"chat_id": chat_id},
                         files={"photo": files["p0"]})
            else:
                media = [{"type": "photo", "media": f"attach://{k}"} for k in files]
                telegram("sendMediaGroup",
                         data={"chat_id": chat_id, "media": json.dumps(media)},
                         files=files)
        finally:
            for f in files.values():
                f.close()
        time.sleep(3)


def main():
    chat_id = os.environ["TELEGRAM_CHAT_ID"]
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(fetch, TOKENS))

    paths, greens, failed = [], [], []
    for token, df in results:                               # draw one by one
        if df is None:
            failed.append(token)
            continue
        path, state = chart(token, df)
        paths.append(path)
        if state == "GREEN":
            greens.append(token)

    text = f"+DI scan (1d)\nGreen {len(greens)}/{len(paths)}: {', '.join(greens) or 'none'}"
    if failed:
        text += f"\nFailed: {', '.join(failed)}"
    telegram("sendMessage", data={"chat_id": chat_id, "text": text})
    send_charts(paths, chat_id)
    if not paths:
        raise SystemExit("No data for any token")


if __name__ == "__main__":
    main()
