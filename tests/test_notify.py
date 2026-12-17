from datetime import date

from stockbot import notify


def test_odds_and_level_roundtrip():
    lvl = notify.level_for_odds(100.0, 0.03, 10, 0.5)
    assert lvl < 100.0
    assert abs(notify.touch_odds(100.0, lvl, 0.03, 10) - 0.5) < 1e-3
    up = notify.level_for_odds(100.0, 0.03, 10, 0.3, down=False)
    assert up > 100.0 and abs(notify.touch_odds(100.0, up, 0.03, 10) - 0.3) < 1e-3
    assert notify.touch_odds(100.0, 50.0, 0.01, 1) < 1e-6


def test_trading_days_and_dedupe(tmp_path, monkeypatch):
    assert notify.trading_days_until(date(2026, 12, 21), date(2026, 12, 18)) == 1      # Fri -> Mon
    monkeypatch.setattr(notify, "SENT_FILE", tmp_path / "sent.json")
    d = date(2026, 12, 18)
    assert notify._mark("eod", d) and not notify._mark("eod", d)
    assert "eod" not in (tmp_path / "sent.json").read_text()                          # keys are hashed
    assert notify._mark("eod", date(2026, 12, 21))


def test_book_parsing(monkeypatch):
    monkeypatch.setenv("MY_BOOK", '{"cash": 100, "hold": {"NVDA": [1, 30]}, "orders": [["NVDA", "buy", 25, 2, "2027-01-01"]]}')
    b = notify.book_from_env()
    assert notify.codes(b) == ["NVDA"] and notify.open_buy_cost(b) == 50
    assert notify.symbols(b, "XYZ") == ("XYZ.TO", "XYZ", "XYZ") and notify.proxy(b, "CHPS")
