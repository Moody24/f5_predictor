#!/usr/bin/env python3
"""
statcast_pull.py — Rolling-window Statcast stats for HR prop betting.

Usage:
  python statcast_pull.py --player "Julio Rodriguez" --type batter --days 30
  python statcast_pull.py --player "Julio Rodriguez" --type batter --days 30 --vs RHP
  python statcast_pull.py --player "Zack Littell"    --type pitcher --starts 5
  python statcast_pull.py --player-id 592450         --type batter  --days 30
  python statcast_pull.py --player "Aaron Judge"     --type batter  --days 30 --csv
  python statcast_pull.py --player "Zack Littell"    --type pitcher --starts 5 --csv --out littell.csv
"""

import argparse
import csv
import sys
import unicodedata
import warnings
from datetime import date, timedelta
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# ── pybaseball import ──────────────────────────────────────────────────────────
try:
    from pybaseball import cache, playerid_lookup, statcast_batter, statcast_pitcher

    cache.enable()
except ImportError:
    print("ERROR: pybaseball not installed.  Run: pip install pybaseball")
    sys.exit(1)

# ── Constants ──────────────────────────────────────────────────────────────────
MIN_PA = 15
MIN_STARTS = 1

# FanGraphs 2024 wOBA weights
_W = {
    "walk": 0.689,
    "intent_walk": 0.689,
    "hit_by_pitch": 0.722,
    "single": 0.884,
    "double": 1.261,
    "triple": 1.601,
    "home_run": 2.063,
}
NON_AB = frozenset(
    {"walk", "intent_walk", "hit_by_pitch", "sac_fly", "sac_fly_double_play",
     "sac_bunt", "catcher_interf"}
)
OUT_EVENTS = frozenset(
    {"strikeout", "field_out", "force_out", "grounded_into_double_play",
     "double_play", "strikeout_double_play", "fielders_choice_out",
     "fielders_choice", "sac_fly", "sac_fly_double_play", "sac_bunt",
     "sac_bunt_double_play", "other_out"}
)
DOUBLE_OUT = frozenset(
    {"grounded_into_double_play", "double_play", "strikeout_double_play",
     "sac_fly_double_play", "sac_bunt_double_play"}
)


# ── Utilities ──────────────────────────────────────────────────────────────────

def _strip_accents(s: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", s.lower())
        if unicodedata.category(c) != "Mn"
    )


def lookup_player(name: str, player_id: int = None) -> tuple:
    """Return (mlbam_id, display_name).  Handles accented names via fuzzy fallback."""
    if player_id:
        return player_id, f"ID:{player_id}"

    parts = name.strip().split(None, 1)
    if len(parts) < 2:
        raise ValueError(f"Provide full name (first last).  Got: {name!r}")
    first, last = parts[0], parts[1]

    result = playerid_lookup(last, first)
    if result.empty:
        result = playerid_lookup(last, first, fuzzy=True)

    if result.empty:
        raise ValueError(
            f"Player not found: {name!r}\n"
            "Tip: find the MLBAM ID at baseball.savant.mlb.com and pass --player-id."
        )

    row = result.sort_values("mlb_played_last", ascending=False).iloc[0]
    display = f"{row['name_first'].title()} {row['name_last'].title()}"
    return int(row["key_mlbam"]), display


def _ip_str(outs: int) -> str:
    """Convert raw out-count to traditional IP notation (e.g. 17 outs → '5.2')."""
    return f"{outs // 3}.{outs % 3}"


def _date_range(days: int) -> tuple:
    end = date.today()
    start = end - timedelta(days=days)
    return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")


def _final_pa(df: pd.DataFrame) -> pd.DataFrame:
    """One row per plate appearance: the pitch row that carries the terminal event."""
    return (
        df[df["events"].notna()]
        .drop_duplicates(subset=["game_pk", "at_bat_number"], keep="last")
    )


def _barrels(df: pd.DataFrame) -> pd.Series:
    """Boolean Series marking barrels.  Uses launch_speed_angle==6 when available."""
    if "launch_speed_angle" in df.columns:
        return df["launch_speed_angle"] == 6
    return (df["launch_speed"] >= 98) & df["launch_angle"].between(26, 30)


def _fmt(val, dec: int = 1, suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
        return "N/A"
    return f"{val:.{dec}f}{suffix}"


def _row(label: str, value: str, w: int = 28) -> str:
    return f"  {label:<{w}} {value}"


def _warn(n: int, threshold: int, unit: str) -> str:
    if n < threshold:
        return f"\n  *** SMALL SAMPLE: {n} {unit} (threshold: {threshold}) ***\n"
    return ""


# ── Batter ─────────────────────────────────────────────────────────────────────

def _batter_stats(df: pd.DataFrame, vs_hand: str = None) -> dict:
    """Compute batter metrics from raw pitch-level Statcast data."""
    if vs_hand:
        df = df[df["p_throws"] == vs_hand.upper()]

    pa_df = _final_pa(df)
    pa = len(pa_df)
    ab = len(pa_df[~pa_df["events"].isin(NON_AB)])
    batted = pa_df[pa_df["launch_speed"].notna()]
    bbe = len(batted)

    s: dict = {"pa": pa, "ab": ab, "bbe": bbe}
    if pa == 0:
        return s

    n1 = len(pa_df[pa_df["events"] == "single"])
    n2 = len(pa_df[pa_df["events"] == "double"])
    n3 = len(pa_df[pa_df["events"] == "triple"])
    hr = len(pa_df[pa_df["events"] == "home_run"])
    hits = n1 + n2 + n3 + hr
    tb = n1 + 2 * n2 + 3 * n3 + 4 * hr

    s["hr"] = hr
    s["avg"] = hits / max(ab, 1)
    s["slg"] = tb / max(ab, 1)
    s["iso"] = s["slg"] - s["avg"]

    woba_num = sum(len(pa_df[pa_df["events"] == ev]) * w for ev, w in _W.items())
    woba_den = pa - len(pa_df[pa_df["events"].isin({"sac_bunt", "catcher_interf"})])
    s["woba"] = woba_num / max(woba_den, 1)

    if "estimated_woba_using_speedangle" in df.columns:
        xw = pa_df["estimated_woba_using_speedangle"].dropna()
        s["xwoba"] = float(xw.mean()) if len(xw) else np.nan

    if bbe:
        s["barrel_pct"] = _barrels(batted).sum() / bbe * 100
        s["hard_hit_pct"] = (batted["launch_speed"] >= 95).sum() / bbe * 100
        s["avg_ev"] = float(batted["launch_speed"].mean())
        s["max_ev"] = float(batted["launch_speed"].max())
        s["sweet_spot_pct"] = batted["launch_angle"].between(8, 32).sum() / bbe * 100

    return s


def _print_batter_block(stats: dict, title: str) -> None:
    W = 64
    print(f"\n  {'─' * W}")
    print(f"  {title}")
    print(f"  {'─' * W}")
    warn = _warn(stats.get("pa", 0), MIN_PA, "PA")
    if warn:
        print(warn, end="")
    print(_row("PA / AB / BBE",
               f"{stats.get('pa', 'N/A')} / {stats.get('ab', 'N/A')} / {stats.get('bbe', 'N/A')}"))
    print(_row("HR",             str(stats.get("hr", "N/A"))))
    print(_row("AVG",            _fmt(stats.get("avg"), 3)))
    print(_row("SLG",            _fmt(stats.get("slg"), 3)))
    print(_row("ISO  (SLG − AVG)", _fmt(stats.get("iso"), 3)))
    print(_row("wOBA",           _fmt(stats.get("woba"), 3)))
    print(_row("xwOBA",          _fmt(stats.get("xwoba"), 3)))
    print()
    print(_row("Barrel%",              _fmt(stats.get("barrel_pct"), 1, "%")))
    print(_row("Hard-Hit%  (≥95 mph)", _fmt(stats.get("hard_hit_pct"), 1, "%")))
    print(_row("Sweet-Spot%  (8–32°)", _fmt(stats.get("sweet_spot_pct"), 1, "%")))
    print(_row("Avg Exit Velocity",    _fmt(stats.get("avg_ev"), 1, " mph")))
    print(_row("Max Exit Velocity",    _fmt(stats.get("max_ev"), 1, " mph")))
    print(f"  {'─' * W}")


# ── CSV helpers ───────────────────────────────────────────────────────────────

def _r(v, dec: int = 3):
    """Round float for CSV output; return empty string for NaN/None."""
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return ""
    return round(float(v), dec)


def _batter_csv_row(stats: dict, player: str, mlbam_id: int,
                    window_start: str, window_end: str, days: int,
                    split: str) -> dict:
    return {
        "player":          player,
        "mlbam_id":        mlbam_id,
        "window_start":    window_start,
        "window_end":      window_end,
        "days":            days,
        "split":           split,
        "pa":              stats.get("pa", ""),
        "ab":              stats.get("ab", ""),
        "bbe":             stats.get("bbe", ""),
        "hr":              stats.get("hr", ""),
        "avg":             _r(stats.get("avg"), 3),
        "slg":             _r(stats.get("slg"), 3),
        "iso":             _r(stats.get("iso"), 3),
        "woba":            _r(stats.get("woba"), 3),
        "xwoba":           _r(stats.get("xwoba"), 3),
        "barrel_pct":      _r(stats.get("barrel_pct"), 1),
        "hard_hit_pct":    _r(stats.get("hard_hit_pct"), 1),
        "sweet_spot_pct":  _r(stats.get("sweet_spot_pct"), 1),
        "avg_ev":          _r(stats.get("avg_ev"), 1),
        "max_ev":          _r(stats.get("max_ev"), 1),
        "small_sample":    "YES" if stats.get("pa", 0) < MIN_PA else "",
    }


def _write_csv(rows: list, path: str, fieldnames: list) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"\n  CSV written → {path}")


# Batter CSV column order
_BATTER_FIELDS = [
    "player", "mlbam_id", "window_start", "window_end", "days", "split",
    "pa", "ab", "bbe", "hr", "avg", "slg", "iso", "woba", "xwoba",
    "barrel_pct", "hard_hit_pct", "sweet_spot_pct", "avg_ev", "max_ev",
    "small_sample",
]

# Pitcher per-start CSV column order
_PITCHER_START_FIELDS = [
    "player", "mlbam_id", "window_start", "window_end", "num_starts",
    "section", "date", "ip", "ip_outs", "hr", "bbe",
    "barrel_pct", "hard_hit_pct", "avg_la", "avg_ev",
]

# Pitcher summary + arsenal CSV column order
_PITCHER_SUMMARY_FIELDS = [
    "player", "mlbam_id", "window_start", "window_end", "num_starts",
    "section",
    "total_ip", "total_hr", "hr9",
    "bbe", "barrel_pct_allowed", "hard_hit_pct_allowed",
    "avg_ev_against", "avg_la_against", "xwoba_against",
]

_PITCHER_ARSENAL_FIELDS = [
    "player", "mlbam_id", "window_start", "window_end", "num_starts",
    "section", "pitch_type", "usage_pct", "n_pitches", "bbe", "hard_hit_pct",
]


def batter_report(player_name: str, days: int = 30, vs_hand: str = None,
                  player_id: int = None, csv_out: str = None) -> None:
    start_dt, end_dt = _date_range(days)
    mlbam_id, display = lookup_player(player_name, player_id)

    print(f"\n{'=' * 66}")
    print(f"  BATTER  |  {display}  (MLBAM: {mlbam_id})")
    print(f"  Window  |  {start_dt}  →  {end_dt}  ({days} days)")
    if vs_hand:
        print(f"  Split   |  vs {'LHP' if vs_hand == 'L' else 'RHP'} only")
    print(f"{'=' * 66}")
    print("  Fetching Statcast…", end="", flush=True)

    df = statcast_batter(start_dt, end_dt, mlbam_id)
    print(f" {len(df):,} pitches loaded.")

    if df.empty:
        print("  WARNING: No data returned.  Check player name and date range.")
        return

    csv_rows = []

    if vs_hand:
        stats = _batter_stats(df, vs_hand)
        label = f"vs {'LHP' if vs_hand == 'L' else 'RHP'}  ({stats.get('pa', 0)} PA)"
        _print_batter_block(stats, label)
        if csv_out:
            csv_rows.append(_batter_csv_row(
                stats, display, mlbam_id, start_dt, end_dt, days,
                f"vs_{'LHP' if vs_hand == 'L' else 'RHP'}"
            ))
    else:
        overall = _batter_stats(df)
        _print_batter_block(overall, f"Overall  ({overall.get('pa', 0)} PA)")
        if csv_out:
            csv_rows.append(_batter_csv_row(
                overall, display, mlbam_id, start_dt, end_dt, days, "Overall"
            ))
        for hand, label in [("R", "vs RHP"), ("L", "vs LHP")]:
            split = _batter_stats(df, hand)
            if split.get("pa", 0) > 0:
                _print_batter_block(split, f"{label}  ({split.get('pa', 0)} PA)")
                if csv_out:
                    csv_rows.append(_batter_csv_row(
                        split, display, mlbam_id, start_dt, end_dt, days,
                        f"vs_{'RHP' if hand == 'R' else 'LHP'}"
                    ))

    if csv_out and csv_rows:
        _write_csv(csv_rows, csv_out, _BATTER_FIELDS)


# ── Pitcher ────────────────────────────────────────────────────────────────────

def pitcher_report(player_name: str, num_starts: int = 5,
                   player_id: int = None, csv_out: str = None) -> None:
    days_back = max(num_starts * 8 + 14, 50)
    start_dt, _ = _date_range(days_back)
    end_dt = date.today().strftime("%Y-%m-%d")

    mlbam_id, display = lookup_player(player_name, player_id)

    print(f"\n{'=' * 66}")
    print(f"  PITCHER  |  {display}  (MLBAM: {mlbam_id})")
    print(f"  Request  |  last {num_starts} starts")
    print(f"  Search   |  {start_dt}  →  {end_dt}")
    print(f"{'=' * 66}")
    print("  Fetching Statcast…", end="", flush=True)

    df = statcast_pitcher(start_dt, end_dt, mlbam_id)
    print(f" {len(df):,} pitches loaded.")

    if df.empty:
        print("  WARNING: No data returned.")
        return

    # Identify starts (game_pk), most recent first
    game_dates = (
        df.groupby("game_pk")["game_date"]
        .first()
        .sort_values(ascending=False)
    )

    n_found = len(game_dates)
    actual = min(num_starts, n_found)

    if n_found < num_starts:
        print(f"  NOTE: Only {n_found} start(s) found in search window (requested {num_starts})")
    print(_warn(actual, MIN_STARTS, "start(s)"), end="")

    game_pks = game_dates.index[:actual].tolist()
    df_w = df[df["game_pk"].isin(game_pks)].copy()

    win_start = str(game_dates.values[actual - 1])[:10]
    win_end = str(game_dates.values[0])[:10]
    print(f"\n  Actual window: {win_start}  →  {win_end}  ({actual} start(s))")

    # ── Per-Start Table ──────────────────────────────────────────────────────
    W = 74
    print(f"\n  {'─' * W}")
    print(f"  {'Date':<12} {'IP':>5} {'HR':>4} {'BBE':>5} {'Barrel%':>9} "
          f"{'HH%':>7} {'Avg LA':>8} {'Avg EV':>8}")
    print(f"  {'─' * W}")

    total_outs, total_hr = 0, 0
    start_csv_rows = []

    start_order = sorted(game_pks, key=lambda g: game_dates[g])
    for gk in start_order:
        g_df = df[df["game_pk"] == gk]
        gdate = str(g_df["game_date"].iloc[0])[:10]
        pa_g = _final_pa(g_df)

        outs = sum(
            2 if e in DOUBLE_OUT else 1
            for e in pa_g["events"].dropna()
            if e in OUT_EVENTS
        )
        hr_g = len(pa_g[pa_g["events"] == "home_run"])
        total_outs += outs
        total_hr += hr_g

        b_g = pa_g[pa_g["launch_speed"].notna()]
        bbe_g = len(b_g)
        barrel_g = _barrels(b_g).sum() / bbe_g * 100 if bbe_g else np.nan
        hh_g = (b_g["launch_speed"] >= 95).sum() / bbe_g * 100 if bbe_g else np.nan
        la_g = float(b_g["launch_angle"].mean()) if bbe_g else np.nan
        ev_g = float(b_g["launch_speed"].mean()) if bbe_g else np.nan

        print(
            f"  {gdate:<12} {_ip_str(outs):>5} {hr_g:>4} {bbe_g:>5}"
            f" {_fmt(barrel_g, 1, '%'):>9} {_fmt(hh_g, 1, '%'):>7}"
            f" {_fmt(la_g, 1, '°'):>8} {_fmt(ev_g, 1):>8}"
        )
        start_csv_rows.append({
            "player": display, "mlbam_id": mlbam_id,
            "window_start": win_start, "window_end": win_end,
            "num_starts": actual, "section": "per_start",
            "date": gdate, "ip": _ip_str(outs), "ip_outs": outs,
            "hr": hr_g, "bbe": bbe_g,
            "barrel_pct": _r(barrel_g, 1), "hard_hit_pct": _r(hh_g, 1),
            "avg_la": _r(la_g, 1), "avg_ev": _r(ev_g, 1),
        })

    # Totals / averages row
    b_all = (
        df_w[df_w["launch_speed"].notna()]
        .drop_duplicates(subset=["game_pk", "at_bat_number"])
    )
    bbe_all = len(b_all)
    barrel_all = _barrels(b_all).sum() / bbe_all * 100 if bbe_all else np.nan
    hh_all = (b_all["launch_speed"] >= 95).sum() / bbe_all * 100 if bbe_all else np.nan
    la_all = float(b_all["launch_angle"].mean()) if bbe_all else np.nan
    ev_all = float(b_all["launch_speed"].mean()) if bbe_all else np.nan

    print(f"  {'─' * W}")
    print(
        f"  {'TOTAL/AVG':<12} {_ip_str(total_outs):>5} {total_hr:>4} {bbe_all:>5}"
        f" {_fmt(barrel_all, 1, '%'):>9} {_fmt(hh_all, 1, '%'):>7}"
        f" {_fmt(la_all, 1, '°'):>8} {_fmt(ev_all, 1):>8}"
    )
    print(f"  {'─' * W}")

    # ── Summary Box ──────────────────────────────────────────────────────────
    total_ip_dec = total_outs / 3  # decimal IP for HR/9 calculation
    hr9 = total_hr / max(total_ip_dec, 0.01) * 9

    print(f"\n  {actual}-Start Summary")
    print(f"  {'─' * 44}")
    print(_row("Total IP",          _ip_str(total_outs)))
    print(_row("Total HR Allowed",  str(total_hr)))
    print(_row("HR/9",              _fmt(hr9, 2)))
    print(_row("ER/Start",          "N/A  (source: FanGraphs or BRef)"))

    if bbe_all:
        print(f"\n  Statcast vs. Batters  ({bbe_all} BBE,  {actual} starts)")
        print(f"  {'─' * 44}")
        print(_row("Barrel% Allowed",   _fmt(barrel_all, 1, "%")))
        print(_row("Hard-Hit% Allowed", _fmt(hh_all, 1, "%")))
        print(_row("Avg Exit Velo",     _fmt(ev_all, 1, " mph")))
        print(_row("Avg Launch Angle",  _fmt(la_all, 1, "°")))
        if "estimated_woba_using_speedangle" in df_w.columns:
            xw = df_w["estimated_woba_using_speedangle"].dropna()
            if len(xw):
                print(_row("xwOBA Against", _fmt(float(xw.mean()), 3)))

    # ── Arsenal Breakdown ────────────────────────────────────────────────────
    if "pitch_type" in df_w.columns:
        pt_df = df_w[df_w["pitch_type"].notna()]
        total_p = len(pt_df)
        if total_p:
            print(f"\n  Arsenal  ({total_p:,} pitches,  {actual} starts)")
            print(f"  {'─' * 50}")
            print(f"  {'Pitch':<7} {'Usage%':>8} {'# Pitches':>11} "
                  f"{'BBE':>5} {'HH%':>8}")
            print(f"  {'─' * 50}")
            for ptype, grp in sorted(
                pt_df.groupby("pitch_type"), key=lambda x: -len(x[1])
            ):
                usage = len(grp) / total_p * 100
                b_p = grp[grp["launch_speed"].notna()]
                bbe_p = len(b_p)
                hh_p = (b_p["launch_speed"] >= 95).sum() / bbe_p * 100 if bbe_p else np.nan
                print(
                    f"  {ptype:<7} {usage:>7.1f}% {len(grp):>11}"
                    f" {bbe_p:>5} {_fmt(hh_p, 1, '%'):>8}"
                )
            print(f"  {'─' * 50}")

    # ── CSV output ───────────────────────────────────────────────────────────
    if csv_out:
        # Sheet 1: per-start rows
        _write_csv(start_csv_rows, csv_out, _PITCHER_START_FIELDS)

        # Sheet 2: summary (append suffix)
        p = Path(csv_out)
        summary_path = str(p.with_stem(p.stem + "_summary"))
        xwoba_against = ""
        if "estimated_woba_using_speedangle" in df_w.columns:
            xw = df_w["estimated_woba_using_speedangle"].dropna()
            xwoba_against = _r(float(xw.mean()), 3) if len(xw) else ""
        _write_csv([{
            "player": display, "mlbam_id": mlbam_id,
            "window_start": win_start, "window_end": win_end,
            "num_starts": actual, "section": "summary",
            "total_ip": _ip_str(total_outs), "total_hr": total_hr,
            "hr9": _r(total_hr / max(total_outs / 3, 0.01) * 9, 2),
            "bbe": bbe_all,
            "barrel_pct_allowed": _r(barrel_all, 1),
            "hard_hit_pct_allowed": _r(hh_all, 1),
            "avg_ev_against": _r(ev_all, 1),
            "avg_la_against": _r(la_all, 1),
            "xwoba_against": xwoba_against,
        }], summary_path, _PITCHER_SUMMARY_FIELDS)

        # Sheet 3: arsenal (append suffix)
        arsenal_path = str(p.with_stem(p.stem + "_arsenal"))
        arsenal_rows = []
        if "pitch_type" in df_w.columns:
            pt_df = df_w[df_w["pitch_type"].notna()]
            total_p = len(pt_df)
            for ptype, grp in sorted(
                pt_df.groupby("pitch_type"), key=lambda x: -len(x[1])
            ):
                b_p = grp[grp["launch_speed"].notna()]
                bbe_p = len(b_p)
                hh_p = (b_p["launch_speed"] >= 95).sum() / bbe_p * 100 if bbe_p else np.nan
                arsenal_rows.append({
                    "player": display, "mlbam_id": mlbam_id,
                    "window_start": win_start, "window_end": win_end,
                    "num_starts": actual, "section": "arsenal",
                    "pitch_type": ptype,
                    "usage_pct": _r(len(grp) / total_p * 100, 1),
                    "n_pitches": len(grp), "bbe": bbe_p,
                    "hard_hit_pct": _r(hh_p, 1),
                })
        if arsenal_rows:
            _write_csv(arsenal_rows, arsenal_path, _PITCHER_ARSENAL_FIELDS)

    print()


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        prog="statcast_pull.py",
        description="Rolling-window Statcast stats for HR prop betting.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python statcast_pull.py --player "Julio Rodriguez"  --type batter  --days 30
  python statcast_pull.py --player "Julio Rodriguez"  --type batter  --days 30  --vs RHP
  python statcast_pull.py --player "Aaron Judge"      --type batter  --days 14
  python statcast_pull.py --player "Zack Littell"     --type pitcher --starts 5
  python statcast_pull.py --player-id 592450          --type batter  --days 30
""",
    )
    parser.add_argument("--player",    default=None,
                        help='Player full name, e.g. "Julio Rodriguez"')
    parser.add_argument("--player-id", type=int, default=None,
                        help="MLBAM player ID (overrides --player name lookup)")
    parser.add_argument("--type",      required=True, choices=["batter", "pitcher"])
    parser.add_argument("--days",      type=int, default=30,
                        help="Rolling window in days (batter; default 30)")
    parser.add_argument("--starts",    type=int, default=5,
                        help="Last N starts (pitcher; default 5)")
    parser.add_argument("--vs",        choices=["LHP", "RHP", "L", "R"], default=None,
                        help="Filter batter stats by pitcher handedness")
    parser.add_argument("--csv",       action="store_true",
                        help="Also write results to a CSV file")
    parser.add_argument("--out",       default=None,
                        help="CSV output path (default: auto-named from player + date)")
    args = parser.parse_args()

    if not args.player and not args.player_id:
        parser.error("Provide --player NAME or --player-id MLBAM_ID")

    vs_hand = args.vs[0].upper() if args.vs else None
    name = args.player or f"ID:{args.player_id}"

    csv_path = None
    if args.csv:
        if args.out:
            csv_path = args.out
        else:
            slug = (name.lower().replace(" ", "_").replace(":", "") +
                    "_" + args.type + "_" + date.today().strftime("%Y%m%d"))
            csv_path = slug + ".csv"

    if args.type == "batter":
        batter_report(name, days=args.days, vs_hand=vs_hand,
                      player_id=args.player_id, csv_out=csv_path)
    else:
        if vs_hand:
            print("NOTE: --vs is only applicable for batters.  Ignoring.")
        pitcher_report(name, num_starts=args.starts,
                       player_id=args.player_id, csv_out=csv_path)


if __name__ == "__main__":
    main()
