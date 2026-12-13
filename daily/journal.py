#!/usr/bin/env python3
"""S&P500 予想の記録・答え合わせ・成績（標準ライブラリだけで動く）

毎朝の流れ（日本時間6時ごろ、米国市場が閉まった直後）:
    python3 -m daily.journal score     # 昨日までの予想を答え合わせ
    python3 -m daily.journal context   # 成績と教訓を読む（予想の前に）
    python3 -m daily.journal save < prediction.json   # 今日の予想を保存
    python3 -m daily.journal stats     # 成績の表示

データは data/ に置く（git には入れない）:
    data/predictions.jsonl  予想（1日1行、追記のみ）
    data/results.jsonl      答え合わせ（1日1行、追記のみ）
    data/lessons.md         週1の振り返りで書く教訓
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import ssl
import sys
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("SP500_DATA_DIR", BASE_DIR / "data"))
SYMBOL = "^GSPC"

REQUIRED = {
    "target_date": str,      # 予想する米国の取引日 YYYY-MM-DD
    "direction": str,        # "up" / "down"
    "prob_up": (int, float), # 上がる確率 0〜1
    "prev_close": (int, float),
    "pred_low": (int, float),
    "pred_high": (int, float),
    "confidence": str,       # "低" / "中" / "高"
    "reasons": list,         # 根拠（3つ程度）
}


def _p(name: str) -> Path:
    return DATA_DIR / name


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ── 予想の保存 ─────────────────────────────────

def validate(pred: dict) -> list[str]:
    errs = []
    for key, typ in REQUIRED.items():
        if key not in pred:
            errs.append(f"{key} がありません")
        elif not isinstance(pred[key], typ) or isinstance(pred[key], bool):
            errs.append(f"{key} の型が違います")
    if errs:
        return errs
    try:
        dt.date.fromisoformat(pred["target_date"])
    except ValueError:
        errs.append("target_date は YYYY-MM-DD で")
    if pred["direction"] not in ("up", "down"):
        errs.append("direction は up か down")
    if not 0 <= pred["prob_up"] <= 1:
        errs.append("prob_up は 0〜1")
    elif (pred["direction"] == "up") != (pred["prob_up"] >= 0.5):
        errs.append("direction と prob_up が食い違っています")
    if pred["confidence"] not in ("低", "中", "高"):
        errs.append("confidence は 低/中/高")
    if pred["pred_low"] > pred["pred_high"]:
        errs.append("pred_low が pred_high より大きい")
    if not pred["reasons"]:
        errs.append("reasons が空です")
    return errs


def save(pred: dict, now: dt.datetime | None = None) -> dict:
    errs = validate(pred)
    if errs:
        raise ValueError("; ".join(errs))
    existing = {p["target_date"] for p in read_jsonl(_p("predictions.jsonl"))}
    if pred["target_date"] in existing:
        raise ValueError(f"{pred['target_date']} の予想はもう保存されています（上書きしません）")
    row = dict(pred)
    row["saved_at"] = (now or dt.datetime.now(dt.timezone.utc)).isoformat(timespec="seconds")
    append_jsonl(_p("predictions.jsonl"), row)
    return row


# ── 実際の終値 ─────────────────────────────────

def _ssl_context() -> ssl.SSLContext:
    try:
        import certifi  # type: ignore
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def fetch_closes(days: int = 40) -> dict[str, float]:
    """Yahoo Finance から ^GSPC の日足終値 {YYYY-MM-DD: close}（米国東部の日付）"""
    url = (
        "https://query1.finance.yahoo.com/v8/finance/chart/%5EGSPC"
        f"?range={days}d&interval=1d"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30, context=_ssl_context()) as r:
        data = json.load(r)
    res = data["chart"]["result"][0]
    offset = res["meta"].get("gmtoffset", -18000)
    closes = res["indicators"]["quote"][0]["close"]
    out = {}
    for ts, c in zip(res["timestamp"], closes):
        if c is None:
            continue
        d = dt.datetime.fromtimestamp(ts + offset, dt.timezone.utc).date().isoformat()
        out[d] = round(float(c), 2)
    return out


# ── 答え合わせ ─────────────────────────────────

def score_one(pred: dict, closes: dict[str, float]) -> dict | None:
    t = pred["target_date"]
    if t not in closes:
        return None
    earlier = [d for d in closes if d < t]
    prev = closes[max(earlier)] if earlier else pred["prev_close"]
    actual = closes[t]
    went_up = actual > prev
    outcome = 1.0 if went_up else 0.0
    return {
        "target_date": t,
        "prev_close": prev,
        "actual_close": actual,
        "change_pct": round((actual / prev - 1) * 100, 3),
        "actual_direction": "up" if went_up else "down",
        "hit": pred["direction"] == ("up" if went_up else "down"),
        "in_range": pred["pred_low"] <= actual <= pred["pred_high"],
        "brier": round((pred["prob_up"] - outcome) ** 2, 4),
        "confidence": pred["confidence"],
    }


def score(closes: dict[str, float] | None = None, today: dt.date | None = None) -> list[dict]:
    preds = read_jsonl(_p("predictions.jsonl"))
    done = {r["target_date"] for r in read_jsonl(_p("results.jsonl"))}
    todo = [p for p in preds if p["target_date"] not in done]
    if not todo:
        return []
    if closes is None:
        closes = fetch_closes()
    today = today or dt.date.today()
    new = []
    for p in todo:
        r = score_one(p, closes)
        if r is None:
            continue
        # 当日の終値がまだ動いている可能性があるので、今日の日付は採点しない
        if r["target_date"] >= today.isoformat() and os.environ.get("SP500_SCORE_TODAY") != "1":
            continue
        append_jsonl(_p("results.jsonl"), r)
        new.append(r)
    return new


# ── 成績 ───────────────────────────────────────

def stats(last: int | None = None) -> dict:
    results = sorted(read_jsonl(_p("results.jsonl")), key=lambda r: r["target_date"])
    if last:
        results = results[-last:]
    n = len(results)
    if n == 0:
        return {"n": 0}
    hits = sum(r["hit"] for r in results)
    ups = sum(r["actual_direction"] == "up" for r in results)
    # 比べる相手：「前の日と同じ向き」
    same_as_prev = sum(
        1 for a, b in zip(results, results[1:]) if a["actual_direction"] == b["actual_direction"]
    )
    by_conf = {}
    for c in ("低", "中", "高"):
        rs = [r for r in results if r["confidence"] == c]
        if rs:
            by_conf[c] = {"n": len(rs), "hit_rate": round(sum(r["hit"] for r in rs) / len(rs), 3)}
    return {
        "n": n,
        "hit_rate": round(hits / n, 3),
        "always_up_rate": round(ups / n, 3),
        "same_as_prev_rate": round(same_as_prev / (n - 1), 3) if n > 1 else None,
        "range_hit_rate": round(sum(r["in_range"] for r in results) / n, 3),
        "brier": round(sum(r["brier"] for r in results) / n, 4),
        "brier_coin": 0.25,
        "by_confidence": by_conf,
    }


def format_stats(s: dict, title: str) -> str:
    if s["n"] == 0:
        return f"{title}: まだ答え合わせの記録がありません"
    lines = [
        f"{title}（{s['n']}日）",
        f"- 向きの当たり率: {s['hit_rate']:.0%}（いつも「上」と言った場合: {s['always_up_rate']:.0%}"
        + (f"、前日と同じ向き: {s['same_as_prev_rate']:.0%}" if s["same_as_prev_rate"] is not None else "")
        + "）",
        f"- 予想の幅に入った率: {s['range_hit_rate']:.0%}",
        f"- 確率の誤差(Brier): {s['brier']}（コイン投げは 0.25、小さいほど良い）",
    ]
    for c, v in s["by_confidence"].items():
        lines.append(f"- 確信度「{c}」: {v['hit_rate']:.0%}（{v['n']}日）")
    return "\n".join(lines)


def context(n_recent: int = 10) -> str:
    parts = [format_stats(stats(), "これまでの成績"), format_stats(stats(20), "直近20日")]
    preds = {p["target_date"]: p for p in read_jsonl(_p("predictions.jsonl"))}
    recent = sorted(read_jsonl(_p("results.jsonl")), key=lambda r: r["target_date"])[-n_recent:]
    if recent:
        parts.append("直近の答え合わせ")
        for r in recent:
            p = preds.get(r["target_date"], {})
            mark = "○" if r["hit"] else "×"
            parts.append(
                f"- {r['target_date']} {mark} 予想 {p.get('direction')}({p.get('prob_up')}) "
                f"→ 実際 {r['change_pct']:+.2f}%  根拠: {' / '.join(p.get('reasons', [])[:3])}"
            )
    lessons = _p("lessons.md")
    parts.append("教訓（data/lessons.md）")
    parts.append(lessons.read_text(encoding="utf-8").strip() if lessons.exists() else "まだありません")
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sv = sub.add_parser("save", help="予想を保存（JSON を標準入力かファイルで）")
    sv.add_argument("file", nargs="?")
    sc = sub.add_parser("score", help="答え合わせ")
    sc.add_argument("--close", action="append", default=[], metavar="YYYY-MM-DD=終値",
                    help="Yahoo から取れない時に、調べた終値を手で渡す（前日分も渡す）")
    st = sub.add_parser("stats", help="成績")
    st.add_argument("--last", type=int)
    sub.add_parser("context", help="予想の前に読む成績と教訓")
    a = ap.parse_args(argv)

    if a.cmd == "save":
        raw = Path(a.file).read_text(encoding="utf-8") if a.file else sys.stdin.read()
        try:
            row = save(json.loads(raw))
        except (ValueError, json.JSONDecodeError) as e:
            print(f"保存できません: {e}", file=sys.stderr)
            return 1
        print(f"保存しました: {row['target_date']} {row['direction']} ({row['prob_up']})")
    elif a.cmd == "score":
        closes = None
        if a.close:
            closes = {k: float(v) for k, v in (c.split("=", 1) for c in a.close)}
        try:
            new = score(closes)
        except OSError as e:
            print(f"終値を取れませんでした: {e}。--close YYYY-MM-DD=終値 で渡してください", file=sys.stderr)
            return 2
        if not new:
            print("新しく答え合わせできる予想はありません")
        for r in new:
            print(f"{r['target_date']}: {'当たり' if r['hit'] else '外れ'}（実際 {r['change_pct']:+.2f}%、終値 {r['actual_close']}）")
    elif a.cmd == "stats":
        print(format_stats(stats(a.last), "成績"))
    elif a.cmd == "context":
        print(context())
    return 0


if __name__ == "__main__":
    sys.exit(main())
