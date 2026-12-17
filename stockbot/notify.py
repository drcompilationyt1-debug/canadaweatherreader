"""Phone notes for a personal brokerage book: a morning plan, in-day alerts and an end-of-day summary.

The book comes from the ``MY_BOOK`` environment variable (JSON, kept as a GitHub secret because the repository and
its Actions logs are public) and the notes go to ``https://ntfy.sh/<NTFY_TOPIC>``.  Nothing from the book is ever
printed: the only log lines are counts.

    MY_BOOK = {"cash": 1260.37,
               "hold":   {"NVDA": [89, 31.9159], "GOOG": [19, 45.6121]},          # code: [units, average cost C$]
               "orders": [["NVDA", "buy", 24.79, 11, "2027-01-28"]],              # code, side, limit C$, units, expiry
               "watch":  ["AMZN", "CHPS"],
               "map":    {"XYZ": ["XYZ.NE", "XYZ", "XYZ"]}}                       # optional: CDR quote, US quote, bot key

    python -m stockbot.notify morning|watch|eod|auto [--rank-file data/paper/runner_alpaca.json] [--print]

Light on purpose (yfinance, numpy, requests): the watch workflow runs it without installing the bot.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import logging
import math
import os
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
# BMO CDR code -> (CDR quote on Yahoo, US quote for pre-market and volatility, key in the bot's ranking or None)
SYMBOLS: dict[str, tuple[str, str, str | None]] = {
    "NVDA": ("NVDA.NE", "NVDA", "NVDA"),
    "GOOG": ("GOOG.NE", "GOOG", "GOOGL"),
    "AMZN": ("AMZN.NE", "AMZN", "AMZN"),
    "MSFT": ("MSFT.NE", "MSFT", "MSFT"),
    "GS": ("GS.NE", "GS", "GS"),
    "ZSP": ("ZSP.TO", "SPY", "SPY"),        # funds: the US quote is only a pre-market / volatility proxy
    "CHPS": ("CHPS.TO", "SMH", None),
    "ANTH": ("ANTH.TO", "ANT", None),
    "SPCX": ("SPCX.TO", "SPCX", None),
}
PROXIES = {"ZSP", "CHPS"}
NEWS_QUERY = {"NVDA": "Nvidia", "GOOG": "Alphabet Google", "AMZN": "Amazon", "MSFT": "Microsoft", "GS": "Goldman Sachs",
              "ANTH": "Anthropic", "SPCX": "SpaceX", "CHPS": "semiconductor stocks", "ZSP": "S&P 500"}
MOVE_LEVELS = (4.0, 7.0, 10.0)        # in-day alerts when a name's move from yesterday's close crosses one of these (%)
NEAR = 0.02                           # "near your limit" within 2 %
MAX_BYTES = 3900                      # ntfy turns longer messages into attachments
SENT_FILE = Path(".notify/sent.json")


# ----------------------------------------------------------------------------------------------------- maths
def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def touch_odds(price: float, level: float, sigma: float, days: float) -> float:
    """Chance a driftless random walk with daily log-vol ``sigma`` touches ``level`` within ``days`` trading days."""
    if price <= 0 or level <= 0 or sigma <= 0 or days <= 0:
        return 0.0
    k = abs(math.log(level / price))
    return min(1.0, 2.0 * (1.0 - _phi(k / (sigma * math.sqrt(days)))))


def level_for_odds(price: float, sigma: float, days: float, odds: float, down: bool = True) -> float:
    """The limit that ``touch_odds`` puts at ``odds`` (bisection on the distance)."""
    lo, hi = 0.0, 3.0
    for _ in range(60):
        mid = (lo + hi) / 2
        p = 2.0 * (1.0 - _phi(mid / (sigma * math.sqrt(days))))
        lo, hi = (mid, hi) if p > odds else (lo, mid)
    k = (lo + hi) / 2
    return price * math.exp(-k if down else k)


def trading_days_until(d: date, today: date) -> int:
    n, cur = 0, today
    while cur < d:
        cur += timedelta(days=1)
        n += cur.weekday() < 5
    return n


# ----------------------------------------------------------------------------------------------------- data
@contextlib.contextmanager
def _quiet():
    """yfinance prints ticker names on errors; the logs are public, so swallow everything it says."""
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield


def symbols(book: dict, code: str) -> tuple[str, str, str | None]:
    m = (book.get("map") or {}).get(code)
    if m:
        return (m[0], m[1], m[2] if len(m) > 2 else None)
    return SYMBOLS.get(code, (f"{code}.TO", code, code))


def proxy(book: dict, code: str) -> bool:
    m = (book.get("map") or {}).get(code)
    return bool(m[3]) if m and len(m) > 3 else code in PROXIES


def quote(book: dict, code: str, premarket: bool = False) -> dict:
    """CDR price, its US underlying (and pre-market), the CDR/US ratio and the underlying's daily volatility."""
    import numpy as np
    import yfinance as yf

    cdr_sym, us_sym, _ = symbols(book, code)
    q: dict = {"code": code}
    with _quiet():
        try:
            fi = yf.Ticker(cdr_sym).fast_info
            q.update(cdr=float(fi["last_price"]), cdr_prev=float(fi["previous_close"]),
                     cdr_low=float(fi["day_low"]), cdr_high=float(fi["day_high"]))
        except Exception:  # noqa: BLE001
            pass
        try:
            t = yf.Ticker(us_sym)
            h = t.history(period="3mo", auto_adjust=False)["Close"].dropna()
            if len(h) > 5:
                r = np.diff(np.log(h.to_numpy()))[-40:]
                # robust daily vol (median absolute deviation): one +37 % day must not make every limit look easy
                q["vol"] = max(0.01, float(1.4826 * np.median(np.abs(r - np.median(r)))))
                today_bar = h.index[-1].date() == datetime.now(NY).date()
                q["us_prev"] = float(h.iloc[-2] if today_bar else h.iloc[-1])
            q["us"] = float(t.fast_info["last_price"])
            if premarket:
                pm = t.history(period="1d", interval="5m", prepost=True)["Close"].dropna()
                if len(pm):
                    q["us_pre"] = float(pm.iloc[-1])
        except Exception:  # noqa: BLE001
            pass
    if q.get("cdr") and q.get("us") and not proxy(book, code):
        # both are the latest regular-session prices (yesterday's closes before the open), so this is today's CDR factor
        q["ratio"] = q["cdr"] / q["us"]
    return q


def headlines(book: dict, code: str, n: int = 2) -> list[str]:
    import yfinance as yf

    out: list[str] = []
    with _quiet():
        try:
            for item in (yf.Ticker(symbols(book, code)[1]).news or [])[:n]:
                c = item.get("content") or item
                title = (c.get("title") or "").strip()
                if title:
                    out.append(title if len(title) <= 95 else title[:92] + "...")
        except Exception:  # noqa: BLE001
            pass
    return out


def load_ranking(path: str | None) -> tuple[str | None, dict[str, int], list[str]]:
    if not path or not Path(path).exists():
        return None, {}, []
    try:
        ema = json.loads(Path(path).read_text(encoding="utf-8")).get("score_ema") or {}
    except Exception:  # noqa: BLE001
        return None, {}, []
    sc = ema.get("today") or {}
    order = sorted(sc, key=sc.get, reverse=True)
    return ema.get("date"), {t: i for i, t in enumerate(order, 1)}, order


def us_traded_today(today: date) -> bool:
    """Holidays without a calendar: did SPY print a bar today?"""
    import yfinance as yf

    with _quiet():
        try:
            h = yf.Ticker("SPY").history(period="5d", interval="1d")
            return bool(len(h)) and h.index[-1].date() == today
        except Exception:  # noqa: BLE001
            return True


# ----------------------------------------------------------------------------------------------------- book
def book_from_env() -> dict:
    raw = os.environ.get("MY_BOOK", "").strip()
    if not raw:
        return {}
    try:
        b = json.loads(raw)
    except json.JSONDecodeError:
        print("notify: MY_BOOK is not valid JSON")
        return {}
    b.setdefault("hold", {})
    b.setdefault("orders", [])
    b.setdefault("watch", [])
    return b


def codes(book: dict) -> list[str]:
    seen: list[str] = []
    for c in list(book["hold"]) + [o[0] for o in book["orders"]] + list(book["watch"]):
        if c not in seen:
            seen.append(c)
    return seen


def open_buy_cost(book: dict) -> float:
    return sum(o[2] * o[3] for o in book["orders"] if o[1] == "buy")


def money(x: float) -> str:
    return f"{'-' if x < 0 else ''}C${abs(x):,.0f}" if abs(x) >= 100 else f"{'-' if x < 0 else ''}C${abs(x):.2f}"


def _us(q: dict, cdr_price: float) -> str:
    r = q.get("ratio")
    return f" ≈ US${cdr_price / r:.1f}" if r else ""


def order_lines(book: dict, quotes: dict[str, dict], today: date, live: bool) -> list[str]:
    lines = []
    for code, side, px, units, exp in book["orders"]:
        q = quotes.get(code, {})
        now = q.get("cdr") if live else q.get("cdr_est") or q.get("cdr_prev")
        if not now:
            lines.append(f"{code} {side} {units} @ {px:.2f}")
            continue
        dist = px / now - 1.0
        sig = q.get("vol") or 0.03
        o5, o20 = touch_odds(now, px, sig, 5), touch_odds(now, px, sig, 20)
        tag = ""
        try:
            left = trading_days_until(date.fromisoformat(exp), today)
            if left <= 0:
                tag = "  ⚠️ EXPIRES TODAY"
            elif left <= 2:
                tag = f"  ⚠️ expires in {left}d"
        except ValueError:
            pass
        lines.append(f"{'🟢' if side == 'buy' else '🔴'} {code} {side} ×{units} @ {px:.2f}{_us(q, px)} ({dist:+.1%})\n      odds 1w {o5:.0%} · 1m {o20:.0%}{tag}")
    return lines


def holding_lines(book: dict, quotes: dict[str, dict], ranks: dict[str, int], live: bool) -> tuple[list[str], float, float]:
    lines, value, cost = [], 0.0, 0.0
    for code, (units, avg) in book["hold"].items():
        q = quotes.get(code, {})
        px = q.get("cdr") if live else q.get("cdr_est") or q.get("cdr_prev")
        key = symbols(book, code)[2]
        rk = f" · bot #{ranks[key]}" if key and key in ranks else ""
        if not px:
            lines.append(f"{code} {units} @ {avg:.2f}{rk}")
            continue
        value += units * px
        cost += units * avg
        day = ""
        if live and q.get("cdr_prev"):
            day = f" (today {px / q['cdr_prev'] - 1:+.1%})"
        elif not live and q.get("us_pre") and q.get("us_prev"):
            day = f" (pre {q['us_pre'] / q['us_prev'] - 1:+.1%})"
        lines.append(f"{'▲' if px >= avg else '▼'} {code} ×{units}  {avg:.2f} → {px:.2f}{day}\n      P/L {money(units * (px - avg))} ({px / avg - 1:+.1%}){rk}")
    return lines, value, cost


def ideas(book: dict, quotes: dict[str, dict], ranks: dict[str, int], today: date) -> list[str]:
    out: list[str] = []
    gaps = sorted(((q["us_pre"] / q["us_prev"] - 1, c) for c, q in quotes.items() if q.get("us_pre") and q.get("us_prev")),
                  key=lambda g: -abs(g[0]))
    big = [f"{c} {g:+.1%}" for g, c in gaps[:3] if abs(g) >= 0.03]
    if big:
        out.append("big pre-market moves: " + ", ".join(big) + " - limits on the far side fill at the open price or better")
    for code, side, px, units, exp in book["orders"]:
        q = quotes.get(code, {})
        now = q.get("cdr_est") or q.get("cdr_prev")
        if now and abs(px / now - 1) <= 0.03:
            out.append(f"{code} {side} @ {px:.2f} is within 3% - could fill today")
        try:
            if trading_days_until(date.fromisoformat(exp), today) <= 1:
                out.append(f"{code} {side} {units} @ {px:.2f} expires {exp} - renew it if you still want it")
        except ValueError:
            pass
    free = book.get("cash", 0.0) - open_buy_cost(book)
    if free >= 50:
        cands = [c for c in codes(book) if quotes.get(c, {}).get("cdr_prev") and quotes[c].get("vol")]
        cands.sort(key=lambda c: ranks.get(symbols(book, c)[2] or "", 10_000))
        if cands:
            c = cands[0]
            q = quotes[c]
            now = q.get("cdr_est") or q["cdr_prev"]
            hi_px = round(level_for_odds(now, q["vol"], 10, 0.60), 2)
            lo_px = round(level_for_odds(now, q["vol"], 10, 0.30), 2)
            n_hi = int(free * 0.4 // hi_px)
            n_lo = int((free - n_hi * hi_px) // lo_px)
            if n_lo > n_hi > 0 or (n_hi == 0 and n_lo > 0):
                rk = ranks.get(symbols(book, c)[2] or "")
                out.append(f"free cash {money(free)}: {c}{f' (rank {rk})' if rk else ''} dip ladder "
                           + (f"{n_hi} @ {hi_px:.2f} (~60% in 2w) + " if n_hi else "") + f"{n_lo} @ {lo_px:.2f} (~30% in 2w)")
    for code, (units, avg) in book["hold"].items():
        q = quotes.get(code, {})
        now = q.get("cdr_est") or q.get("cdr_prev")
        key = symbols(book, code)[2]
        rk = ranks.get(key) if key else None
        if now and q.get("vol") and rk and rk > 150 and now > avg * 1.08:
            sell = round(level_for_odds(now, q["vol"], 10, 0.40, down=False), 2)
            out.append(f"{code}: +{now / avg - 1:.0%} and the bot ranks it {rk} - a sell limit on part of it at {sell:.2f} (~40% in 2w)")
    return out


def _ladder(px: float, vol: float, budget: float) -> tuple[int, float, int, float] | None:
    """Two dip rungs (~60 % and ~30 % to fill within two weeks), more units on the lower one, within ``budget``."""
    hi = round(level_for_odds(px, vol, 10, 0.60), 2)
    lo = round(level_for_odds(px, vol, 10, 0.30), 2)
    n_hi = int(budget * 0.4 // hi)
    n_lo = int((budget - n_hi * hi) // lo)
    if n_lo <= n_hi and n_hi > 0:                 # keep "more units lower"
        n_hi = max(0, n_lo - 1)
        n_lo = int((budget - n_hi * hi) // lo)
    if n_lo <= 0:
        return None
    return n_hi, hi, n_lo, lo


def us_quote(ticker: str) -> dict:
    """Price, pre-market and robust volatility of a US ticker (bot picks without a CDR in the book)."""
    return quote({"map": {ticker: [ticker, ticker, ticker, True]}}, ticker, premarket=True)


def actions(book: dict, quotes: dict[str, dict], ranks: dict[str, int], order: list[str], today: date) -> list[str]:
    """What to do: (1) with the cash in the book, (2) general limits that do not depend on cash.  Sells always carry a quantity."""
    out = [f"💵 WITH YOUR CASH  (free {money(book.get('cash', 0.0) - open_buy_cost(book))})"]
    free = book.get("cash", 0.0) - open_buy_cost(book)
    held_sells = {o[0] for o in book["orders"] if o[1] == "sell"}
    for code, side, px, units, exp in book["orders"]:
        try:
            if trading_days_until(date.fromisoformat(exp), today) <= 1:
                out.append(f"🔁 Renew {code} {side} ×{units} @ {px:.2f} - expires {exp}")
        except ValueError:
            pass
    cands = [c for c in codes(book) if quotes.get(c, {}).get("vol") and (quotes[c].get("cdr_est") or quotes[c].get("cdr_prev"))]
    cands.sort(key=lambda c: ranks.get(symbols(book, c)[2] or "", 10_000))
    if free >= 25 and cands:
        picks = cands[:2] if free >= 300 else cands[:1]
        for i, c in enumerate(picks):
            q = quotes[c]
            budget = free * (0.6 if len(picks) == 2 and i == 0 else 0.4 if len(picks) == 2 else 1.0)
            lad = _ladder(q.get("cdr_est") or q["cdr_prev"], q["vol"], budget)
            if lad:
                n_hi, hi, n_lo, lo = lad
                rk = ranks.get(symbols(book, c)[2] or "")
                out.append(f"🟢 BUY {c}{f' (bot #{rk})' if rk else ''}: " + (f"×{n_hi} @ {hi:.2f} + " if n_hi else "")
                           + f"×{n_lo} @ {lo:.2f}  = {money(n_hi * hi + n_lo * lo)}")
    else:
        out.append("✋ No new buys - your open orders already use the cash")
    for code, (units, avg) in book["hold"].items():
        q = quotes.get(code, {})
        now = q.get("cdr_est") or q.get("cdr_prev")
        if not now or not q.get("vol") or code in held_sells:
            continue
        key = symbols(book, code)[2]
        rk = ranks.get(key) if key else None
        gain = now / avg - 1
        qty = units // 2 if (rk and rk > 150 and gain >= 0.08) else units // 3 if gain >= 0.15 else 0
        if qty >= 1:
            px = round(max(level_for_odds(now, q["vol"], 10, 0.40, down=False), avg * 1.03), 2)   # never below cost
            out.append(f"🔴 SELL {qty} of {units} {code} @ {px:.2f}  (+{px / avg - 1:.0%} on cost{f' · bot #{rk}' if rk else ''})")
    if len(out) == 1:
        out.append("✅ Nothing new - keep your orders")

    out += ["", "🎯 LIMIT LEVELS  (any cash)", "   buy ≈60% / ≈30% to fill in 2 weeks · sell ≈30%"]
    for c in codes(book):
        q = quotes.get(c, {})
        now = q.get("cdr_est") or q.get("cdr_prev")
        if not now or not q.get("vol"):
            continue
        hi = level_for_odds(now, q["vol"], 10, 0.60)
        lo = level_for_odds(now, q["vol"], 10, 0.30)
        line = f"• {c}  buy {hi:.2f} / {lo:.2f}"
        if c in book["hold"]:
            units = book["hold"][c][0]
            sell = max(level_for_odds(now, q["vol"], 10, 0.30, down=False), book["hold"][c][1] * 1.03)   # never below cost
            line += f"  ·  sell {max(1, units // 3)} of {units} @ {sell:.2f}"
        out.append(line)
    extra = [t for t in order[:5] if t not in {symbols(book, c)[2] for c in codes(book)}]
    for t in extra:
        q = us_quote(t)
        now = q.get("us_pre") or q.get("us")
        if now and q.get("vol"):
            out.append(f"• {t} (bot #{ranks.get(t)}, US$)  buy {level_for_odds(now, q['vol'], 10, 0.60):.2f} / "
                       f"{level_for_odds(now, q['vol'], 10, 0.30):.2f}")
    return out


# ----------------------------------------------------------------------------------------------------- notes
def morning(book: dict, rank_file: str | None, now: datetime) -> tuple[str, str]:
    today = now.date()
    rdate, ranks, order = load_ranking(rank_file)
    quotes = {c: quote(book, c, premarket=True) for c in codes(book)}
    for q in quotes.values():
        if q.get("us_pre") and q.get("us_prev") and q.get("cdr_prev"):
            q["cdr_est"] = q["cdr_prev"] * q["us_pre"] / q["us_prev"]   # where the CDR should open
    mkt = []
    for sym in ("SPY", "QQQ", "SMH"):
        q = quote({}, sym, premarket=True) if sym not in SYMBOLS else {}
        if q.get("us_pre") and q.get("us_prev"):
            mkt.append(f"{sym} {q['us_pre'] / q['us_prev'] - 1:+.1%}")
    lines = actions(book, quotes, ranks, order, today) + ["", f"🌅 PRE-MARKET {now:%H:%M} ET", "   " + (" · ".join(mkt) or "n/a")]
    if order:
        lines += ["", f"🏆 BOT TOP 10  (bars to {rdate})", "   " + " ".join(f"{i}.{t}" for i, t in enumerate(order[:10], 1))]
    hl, value, cost = holding_lines(book, quotes, ranks, live=False)
    if hl:
        lines += ["", f"📊 YOUR BOOK  {money(value)} · P/L {money(value - cost)}"] + hl
    ol = order_lines(book, quotes, today, live=False)
    if ol:
        lines += ["", "📋 YOUR ORDERS"] + ol
    free = book.get("cash", 0.0) - open_buy_cost(book)
    lines += ["", f"💰 Cash {money(book.get('cash', 0.0))} · open buys {money(open_buy_cost(book))} · free {money(free)}"]
    idea = [x for x in ideas(book, quotes, ranks, today) if not x.startswith(("free cash", "NVDA sell", "renew")) and "expires" not in x
            and "sell limit on part" not in x]
    if idea:
        lines += ["", "⚠️ HEADS-UP"] + [f"• {x}" for x in idea]
    news = []
    movers = sorted(quotes, key=lambda c: -abs((quotes[c].get("us_pre") or 0) / (quotes[c].get("us_prev") or 1) - 1))
    for c in [x for x in book["hold"] if x in movers[:2]][:2]:
        for h in headlines(book, c, 2):
            news.append(f"{c}: {h}")
    if news:
        lines += ["", "📰 NEWS"] + [f"• {x}" for x in news]
    lines += ["", "ℹ️ Rough odds from recent swings, not advice."]
    return f"Morning plan {now:%a %b %d}", "\n".join(lines)


def eod(book: dict, rank_file: str | None, now: datetime) -> tuple[str, str]:
    today = now.date()
    rdate, ranks, order = load_ranking(rank_file)
    quotes = {c: quote(book, c) for c in codes(book)}
    hl, value, cost = holding_lines(book, quotes, ranks, live=True)
    day = sum(u * (quotes.get(c, {}).get("cdr", 0) - quotes.get(c, {}).get("cdr_prev", 0)) for c, (u, _a) in book["hold"].items()
              if quotes.get(c, {}).get("cdr") and quotes.get(c, {}).get("cdr_prev"))
    lines = [f"📊 BOOK {money(value)} · today {money(day)} · P/L {money(value - cost)}", ""] + hl
    filled, near = [], []
    for code, side, px, units, exp in book["orders"]:
        q = quotes.get(code, {})
        if side == "buy" and q.get("cdr_low") and q["cdr_low"] <= px:
            filled.append(f"{code} buy {units} @ {px:.2f} (low {q['cdr_low']:.2f})")
        elif side == "sell" and q.get("cdr_high") and q["cdr_high"] >= px:
            filled.append(f"{code} sell {units} @ {px:.2f} (high {q['cdr_high']:.2f})")
        elif q.get("cdr") and abs(px / q["cdr"] - 1) <= 0.03:
            near.append(f"{code} {side} @ {px:.2f} ({px / q['cdr'] - 1:+.1%} away)")
    if filled:
        lines += ["", "✅ PROBABLY FILLED", "   check BMO, then send me the orders page"] + [f"• {x}" for x in filled]
    if near:
        lines += ["", "🎯 CLOSE TO FILLING"] + [f"• {x}" for x in near]
    ol = order_lines(book, quotes, today, live=True)
    if ol:
        lines += ["", "📋 YOUR ORDERS"] + ol
    if order:
        lines += ["", f"🏆 BOT TOP 10  (bars to {rdate})", "   " + " ".join(f"{i}.{t}" for i, t in enumerate(order[:10], 1))]
    return f"Close {now:%a %b %d}", "\n".join(lines)


def _sent() -> dict:
    try:
        return json.loads(SENT_FILE.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _mark(key: str, today: date) -> bool:
    """True the first time ``key`` is seen today.  Keys are hashed: the cache of a public repo is not private."""
    salt = os.environ.get("NTFY_TOPIC", "")
    h = hashlib.sha256((salt + key).encode()).hexdigest()[:16]
    s = _sent()
    day = s.get(today.isoformat(), [])
    if h in day:
        return False
    s = {today.isoformat(): day + [h]}          # only today is kept
    SENT_FILE.parent.mkdir(parents=True, exist_ok=True)
    SENT_FILE.write_text(json.dumps(s), encoding="utf-8")
    return True


def watch(book: dict, until: datetime, poll: float, send_fn) -> int:
    """Poll every ``poll`` seconds until ``until``; alert on big moves and on prices at or near an open limit."""
    n = 0
    while datetime.now(NY) < until:
        now = datetime.now(NY)
        today = now.date()
        if now.time() >= datetime.strptime("09:31", "%H:%M").time():
            quotes = {c: quote(book, c) for c in codes(book)}
            for code, q in quotes.items():
                px, prev = q.get("cdr"), q.get("cdr_prev")
                if not px or not prev:
                    continue
                move = (px / prev - 1) * 100
                for lvl in MOVE_LEVELS:
                    if abs(move) >= lvl and _mark(f"move:{code}:{'up' if move > 0 else 'down'}:{lvl}", today):
                        held = book["hold"].get(code)
                        extra = f"\nYou hold {held[0]} @ {held[1]:.2f}: P/L {money(held[0] * (px - held[1]))}" if held else ""
                        hl = headlines(book, code, 1)
                        send_fn(f"{code} {move:+.1f}% today", f"{code} {px:.2f}{_us(q, px)}, {move:+.1f}% from yesterday's close{extra}"
                                + (f"\n{hl[0]}" if hl else ""), "high" if lvl >= 7 else "default")
                        n += 1
            for code, side, px, units, exp in book["orders"]:
                q = quotes.get(code, {})
                now_px = q.get("cdr")
                if not now_px:
                    continue
                hit = now_px <= px if side == "buy" else now_px >= px
                close = now_px <= px * (1 + NEAR) if side == "buy" else now_px >= px * (1 - NEAR)
                if hit and _mark(f"hit:{code}:{side}:{px}", today):
                    send_fn(f"{code} {side} @ {px:.2f} likely filling", f"{code} is at {now_px:.2f} - your {side} {units} @ {px:.2f} should be filling. "
                            "Check BMO, then send me the orders page.", "high")
                    n += 1
                elif close and not hit and _mark(f"near:{code}:{side}:{px}", today):
                    send_fn(f"{code} near your {side} @ {px:.2f}", f"{code} {now_px:.2f}, {px / now_px - 1:+.1%} from your {side} {units} @ {px:.2f} "
                            f"{_us(q, px)}.", "default")
                    n += 1
        time.sleep(poll)
    return n


# ----------------------------------------------------------------------------------------------------- brief
def google_news(query: str, since: datetime, n: int = 6) -> list[tuple[datetime, str]]:
    """Headlines from Google News RSS newer than ``since`` (newest first)."""
    import feedparser
    from urllib.parse import quote_plus

    out: list[tuple[datetime, str]] = []
    with _quiet():
        try:
            feed = feedparser.parse(f"https://news.google.com/rss/search?q={quote_plus(query + ' stock when:1d')}&hl=en-US&gl=US&ceid=US:en")
            for e in feed.entries:
                t = e.get("published_parsed")
                if not t:
                    continue
                when = datetime(*t[:6], tzinfo=ZoneInfo("UTC")).astimezone(NY)
                if when >= since:
                    out.append((when, (e.get("title") or "").strip()))
        except Exception:  # noqa: BLE001
            pass
    out.sort(key=lambda x: x[0], reverse=True)
    return out[:n]


def overnight_news(book: dict, since: datetime) -> dict[str, list[str]]:
    news: dict[str, list[str]] = {}
    for c in codes(book) + ["MARKET"]:
        q = "stock futures Wall Street" if c == "MARKET" else NEWS_QUERY.get(c, symbols(book, c)[1])
        items = google_news(q, since)
        if items:
            news[c] = [f"{w:%a %H:%M} {t[:140]}" for w, t in items]
    return news


def llm_take(book: dict, quotes: dict[str, dict], ranks: dict[str, int], news: dict[str, list[str]]) -> list[str]:
    """A short read of the overnight news for this book through the bot's free LLM pool.  Only tickers, limits, moves
    and ranks go out - no units, cash or costs."""
    try:
        from .config import load_config
        from .llm import LLMRouter

        router = LLMRouter.from_config(load_config())
        if not router.available:
            return []
    except Exception:  # noqa: BLE001
        return []
    rows = []
    for c in codes(book):
        q = quotes.get(c, {})
        pre = f"{q['us_pre'] / q['us_prev'] - 1:+.1%}" if q.get("us_pre") and q.get("us_prev") else "n/a"
        key = symbols(book, c)[2]
        orders = [f"{side} limit {px:.2f} ({px / (q.get('cdr_est') or q.get('cdr_prev') or px) - 1:+.1%} away)"
                  for cc, side, px, _u, _e in book["orders"] if cc == c]
        rows.append(f"{c} ({NEWS_QUERY.get(c, c)}): held={'yes' if c in book['hold'] else 'no'}, pre-market {pre}, "
                    f"bot rank {ranks.get(key, 'n/a') if key else 'n/a'} of {len(ranks) or 'n/a'}, orders: {'; '.join(orders) or 'none'}")
    heads = "\n".join(f"[{c}] {h}" for c, hs in news.items() for h in hs)
    system = ("You write a pre-market briefing for a long-term retail investor in Canada who holds US stocks through CAD-hedged CDRs "
              "and buys dips with limit orders (more units at lower prices). Be concrete and brief. Only use the facts given; "
              "say when a headline is a rumour or unconfirmed. Never tell them to sell everything or to chase a gap up.")
    user = f"Positions and orders:\n" + "\n".join(rows) + f"\n\nOvernight headlines:\n{heads or 'none'}"
    schema = {"type": "object", "properties": {
        "overnight": {"type": "array", "items": {"type": "string"}, "description": "3-6 bullets: what happened overnight that matters for these names"},
        "risks": {"type": "array", "items": {"type": "string"}, "description": "0-3 things to watch today"},
        "orders": {"type": "array", "items": {"type": "string"}, "description": "0-4 notes on the existing limit orders (keep / why), no new money"}},
        "required": ["overnight"]}
    with _quiet():
        out = router.complete_json(system, user, schema, max_tokens=700) or {}
    lines: list[str] = []
    for k, head in (("overnight", "🌙 OVERNIGHT"), ("risks", "👀 WATCH TODAY"), ("orders", "🧾 ON YOUR ORDERS")):
        items = [str(x).strip() for x in (out.get(k) or []) if str(x).strip()]
        if items:
            lines += [head] + [f"• {x[:220]}" for x in items[:6]] + [""]
    return lines


def brief(book: dict, rank_file: str | None, send_at: str, poll: float, send_fn) -> None:
    """Early-morning run: until ``send_at`` (HH:MM New York) watch pre-market for big moves in held names, then send
    the morning brief: the AI read of the overnight news, the headlines, and the numbers (``morning``)."""
    h, m = map(int, send_at.split(":"))
    now = datetime.now(NY)
    at = now.replace(hour=h, minute=m, second=0, microsecond=0)
    while datetime.now(NY) < at:
        for c in book["hold"]:
            q = quote(book, c, premarket=True)
            if q.get("us_pre") and q.get("us_prev"):
                gap = (q["us_pre"] / q["us_prev"] - 1) * 100
                if abs(gap) >= 4 and _mark(f"pre:{c}:{'up' if gap > 0 else 'down'}", datetime.now(NY).date()):
                    hl = google_news(NEWS_QUERY.get(c, c), datetime.now(NY) - timedelta(hours=14), 2)
                    send_fn(f"{c} {gap:+.1f}% pre-market", f"{c} is {gap:+.1f}% before the open"
                            + "".join(f"\n{t}" for _w, t in hl), "high")
        time.sleep(min(poll, max(30.0, (at - datetime.now(NY)).total_seconds())))
    now = datetime.now(NY)
    if not _mark("brief", now.date()):
        print("notify: brief already sent today")
        return
    prev_close = (now - timedelta(days=3 if now.weekday() == 0 else 1)).replace(hour=16, minute=0, second=0, microsecond=0)
    news = overnight_news(book, prev_close)
    _rd, ranks, _order = load_ranking(rank_file)
    title, numbers = morning(book, rank_file, now)
    quotes = {c: quote(book, c, premarket=True) for c in codes(book)}
    for q in quotes.values():
        if q.get("us_pre") and q.get("us_prev") and q.get("cdr_prev"):
            q["cdr_est"] = q["cdr_prev"] * q["us_pre"] / q["us_prev"]
    take = llm_take(book, quotes, ranks, news)
    heads = []
    for c, hs in news.items():
        heads += [f"{c}: {x}" for x in hs[:2]]
    body = numbers + "\n\n" + "\n".join(take + (["📰 HEADLINES"] + [f"• {h}" for h in heads[:12]] if heads else []))
    send_fn(title.replace("Morning plan", "Morning brief"), body, "default")


# ----------------------------------------------------------------------------------------------------- send
def _tags(title: str) -> str:
    """ntfy shows these as an emoji in front of the title."""
    t = title.lower()
    if t.startswith("morning"):
        return "sunrise"
    if t.startswith("close"):
        return "bell"
    if "filling" in t:
        return "white_check_mark"
    if "near your" in t:
        return "dart"
    if "%" in t:
        return "chart_with_downwards_trend" if " -" in t else "chart_with_upwards_trend"
    return "chart_with_upwards_trend"


def send(title: str, body: str, priority: str = "default", printer: bool = False) -> None:
    if printer:
        print(f"== {title} [{priority}]\n{body}\n")
        return
    topic = os.environ.get("NTFY_TOPIC", "").strip()
    if not topic:
        print("notify: NTFY_TOPIC not set - nothing sent")
        return
    import requests

    parts, cur = [], ""
    for line in body.split("\n"):
        if len((cur + line + "\n").encode()) > MAX_BYTES and cur:
            parts.append(cur)
            cur = ""
        cur += line + "\n"
    parts.append(cur)
    for i, p in enumerate(parts):
        t = title if len(parts) == 1 else f"{title} ({i + 1}/{len(parts)})"
        for attempt in range(3):
            try:
                r = requests.post(f"https://ntfy.sh/{topic}", data=p.strip().encode("utf-8"), timeout=20,
                                  headers={"Title": t.encode("ascii", "ignore").decode(), "Priority": priority, "Tags": _tags(title)})
                if r.ok:
                    break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(5 * (attempt + 1))
    print(f"notify: sent {len(parts)} message(s), {len(body.encode())} bytes")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m stockbot.notify")
    ap.add_argument("what", choices=["brief", "morning", "watch", "eod", "auto"])
    ap.add_argument("--send-at", default="08:00", help="brief: send at HH:MM New York time (watches pre-market until then)")
    ap.add_argument("--rank-file", default="data/paper/runner_alpaca.json")
    ap.add_argument("--until", help="watch until HH:MM New York time")
    ap.add_argument("--poll", type=float, default=300.0)
    ap.add_argument("--print", dest="printer", action="store_true", help="print instead of sending (local use only)")
    a = ap.parse_args(argv)
    book = book_from_env()
    if not book:
        print("notify: MY_BOOK not set - nothing to do")
        return 0

    def snd(t, b, p="default"):
        send(t, b, p, a.printer)

    now = datetime.now(NY)
    hm = now.hour * 60 + now.minute
    what = a.what
    if what == "auto":            # cron jobs: pick the part of the day (the schedules come in DST pairs)
        if 9 * 60 <= hm < 11 * 60 + 50:
            what, until = "watch", "12:50"
        elif 11 * 60 + 50 <= hm < 15 * 60 + 55:
            what, until = "watch+eod", "16:05"
        elif 15 * 60 + 55 <= hm < 20 * 60:
            what, until = "eod", None
        else:
            print("notify: outside the market day - nothing to do")
            return 0
        a.until = a.until or until
        if not us_traded_today(now.date()) and now.time() >= datetime.strptime("10:00", "%H:%M").time():
            print("notify: no US session today")
            return 0
    if what == "brief":
        if now.weekday() >= 5:
            print("notify: weekend - no brief")
            return 0
        brief(book, a.rank_file, a.send_at, min(a.poll, 900.0), snd)
    if what == "morning":
        snd(*morning(book, a.rank_file, now))
    if what.startswith("watch"):
        h, m = map(int, (a.until or "16:05").split(":"))
        until = now.replace(hour=h, minute=m, second=0, microsecond=0)
        n = watch(book, until, a.poll, snd)
        print(f"notify: watch done, {n} alert(s)")
    if what.endswith("eod"):
        if _mark("eod", datetime.now(NY).date()) or a.printer:
            snd(*eod(book, a.rank_file, datetime.now(NY)))
        else:
            print("notify: close note already sent today")
    return 0


if __name__ == "__main__":
    sys.exit(main())
