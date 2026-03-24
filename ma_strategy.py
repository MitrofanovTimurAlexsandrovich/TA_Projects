"""
MA Strategy Analyzer + Trailing Stop Simulator
===============================================
ТЗ: Анализ пересечений цены с МА и Облаками Волатильности + симуляция торговли.

Для каждого тайм-фрейма и каждой МА:
  - rolling MA + rolling std → облака волатильности (±k*std)
  - Детектируем касания/отбития от МА или границ облака
  - Симулируем сделки со следящим стопом
  - Комиссия: 0.18% вход + 0.18% выход = 0.36% круговая
"""

import pandas as pd
import numpy as np
import time
import sys
from typing import Optional
from datetime import datetime

# ═══════════════════════════════════════════════════════
# 1. RICH LOGGER
# ═══════════════════════════════════════════════════════

RESET  = "\033[0m"
BOLD   = "\033[1m"
DIM    = "\033[2m"
RED    = "\033[91m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
BLUE   = "\033[94m"
CYAN   = "\033[96m"
WHITE  = "\033[97m"
GREY   = "\033[90m"


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


def log_header(msg: str) -> None:
    line = "═" * 65
    print(f"\n{BOLD}{BLUE}{line}{RESET}")
    print(f"{BOLD}{BLUE}  {msg}{RESET}")
    print(f"{BOLD}{BLUE}{line}{RESET}")


def log_section(msg: str) -> None:
    print(f"\n{BOLD}{CYAN}  ┌─ {msg} {RESET}")


def log_info(msg: str, indent: int = 4) -> None:
    pad = " " * indent
    print(f"{GREY}[{_ts()}]{RESET}{pad}{WHITE}{msg}{RESET}")


def log_ok(msg: str, indent: int = 4) -> None:
    pad = " " * indent
    print(f"{GREY}[{_ts()}]{RESET}{pad}{GREEN}✓  {msg}{RESET}")


def log_warn(msg: str, indent: int = 4) -> None:
    pad = " " * indent
    print(f"{GREY}[{_ts()}]{RESET}{pad}{YELLOW}⚠  {msg}{RESET}")


def log_skip(msg: str, indent: int = 4) -> None:
    pad = " " * indent
    print(f"{GREY}[{_ts()}]{RESET}{pad}{DIM}↷  {msg}{RESET}")


def log_stat(label: str, value, indent: int = 6) -> None:
    pad = " " * indent
    print(f"{GREY}[{_ts()}]{RESET}{pad}{DIM}{label:<30}{RESET}{BOLD}{WHITE}{value}{RESET}")


def log_trade(direction: str, pnl: float, indent: int = 6) -> None:
    pad = " " * indent
    color = GREEN if pnl >= 0 else RED
    arrow = "▲" if direction == "UP" else "▼"
    sign  = "+" if pnl >= 0 else ""
    print(f"{GREY}[{_ts()}]{RESET}{pad}{color}{arrow} {direction:<4}  PnL: {sign}{pnl:.3f}%{RESET}")


def log_progress(current: int, total: int, label: str = "") -> None:
    pct   = current / total * 100 if total else 0
    filled = int(pct / 5)
    bar   = "█" * filled + "░" * (20 - filled)
    sys.stdout.write(
        f"\r{GREY}[{_ts()}]{RESET}    {CYAN}[{bar}]{RESET} {pct:5.1f}%  {DIM}{label:<30}{RESET}"
    )
    sys.stdout.flush()
    if current >= total:
        print()


# ═══════════════════════════════════════════════════════
# 2. КОНФИГУРАЦИЯ
# ═══════════════════════════════════════════════════════

TIMEFRAMES   = [1, 5, 15, 30, 60, 240, 1440]
MA_PERIODS   = [20, 50, 200, 400, 600, 800, 1000]

STD_MULTIPLIERS_DEFAULT = [0.318, 0.675, 1.0]
STD_MULTIPLIERS_MA20    = [0.318, 0.675, 1.0, 1.15]

FORWARD_HORIZONS_MIN = [10, 30, 60, 240]

# Порог отбития (доля std)
BOUNCE_THRESHOLD_STD = 0.1

# Комиссия за вход и выход (в долях)
COMMISSION_ENTRY = 0.0018   # 0.18%
COMMISSION_EXIT  = 0.0018   # 0.18%
COMMISSION_ROUND = COMMISSION_ENTRY + COMMISSION_EXIT  # 0.36%

# Параметры следящего стопа
TRAILING_STOP_PCT = 1.0        # начальный стоп от цены входа, %
TRAILING_STEP_PCT = 0.5        # шаг подтягивания стопа, %
MAX_BARS_IN_TRADE = 500        # максимум свечей в сделке


# ═══════════════════════════════════════════════════════
# 3. РЕСЕМПЛИНГ
# ═══════════════════════════════════════════════════════

def custom_TF_prepair(table: pd.DataFrame, time_frame_in_min: int) -> pd.DataFrame:
    if 'timestamp' not in table.columns:
        raise ValueError('Нет столбца timestamp')

    table = table.copy()
    table['timestamp'] = pd.to_datetime(table['timestamp'])
    table = table.sort_values('timestamp').set_index('timestamp')

    rule = f'{time_frame_in_min}min'
    start = table.index[0].ceil(rule)
    end   = table.index[-1].floor(rule)
    table = table.loc[start:end]

    counts  = table['open'].resample(rule, label='left', closed='left').count()
    bad     = counts[counts != time_frame_in_min]
    if not bad.empty:
        valid_idx = counts[counts == time_frame_in_min].index
        table = table.loc[valid_idx.min(): valid_idx.max()]

    resampled = table.resample(rule, label='left', closed='left').agg({
        'open': 'first', 'high': 'max', 'low': 'min',
        'close': 'last', 'volume': 'sum', 'turnover': 'sum'
    })

    if resampled.isna().any().any():
        raise ValueError(f'NaN после ресемплинга:\n{resampled[resampled.isna().any(axis=1)]}')

    return resampled.reset_index()


# ═══════════════════════════════════════════════════════
# 4. ИНДИКАТОРЫ
# ═══════════════════════════════════════════════════════

def add_ma_and_bands(df: pd.DataFrame, period: int) -> pd.DataFrame:
    close = df['close']
    ma    = close.rolling(period, min_periods=period).mean()
    std   = close.rolling(period, min_periods=period).std(ddof=1)

    df[f'ma_{period}']  = ma
    df[f'std_{period}'] = std

    mults = STD_MULTIPLIERS_MA20 if period == 20 else STD_MULTIPLIERS_DEFAULT
    for k in mults:
        ks = str(k).replace('.', '_')
        df[f'band_{period}_upper_{ks}'] = ma + k * std
        df[f'band_{period}_lower_{ks}'] = ma - k * std

    return df


def prepare_indicators(df: pd.DataFrame) -> pd.DataFrame:
    for p in MA_PERIODS:
        df = add_ma_and_bands(df, p)
    return df


def get_level_columns(df: pd.DataFrame) -> list[str]:
    cols = []
    for period in MA_PERIODS:
        cols.append(f'ma_{period}')
        mults = STD_MULTIPLIERS_MA20 if period == 20 else STD_MULTIPLIERS_DEFAULT
        for k in mults:
            ks = str(k).replace('.', '_')
            cols.append(f'band_{period}_upper_{ks}')
            cols.append(f'band_{period}_lower_{ks}')
    return [c for c in cols if c in df.columns]


# ═══════════════════════════════════════════════════════
# 5. СЛЕДЯЩИЙ СТОП
# ═══════════════════════════════════════════════════════

def simulate_trailing_stop(
    closes:    np.ndarray,
    highs:     np.ndarray,
    lows:      np.ndarray,
    entry_idx: int,
    direction: str,
    trail_pct: float = TRAILING_STOP_PCT,
    step_pct:  float = TRAILING_STEP_PCT,
    max_bars:  int   = MAX_BARS_IN_TRADE,
) -> dict:
    """
    Симулирует сделку со следящим стопом.

    Логика:
      - LONG (UP) : стоп = максимум достигнутой цены * (1 - trail_pct/100)
      - SHORT (DOWN): стоп = минимум достигнутой цены * (1 + trail_pct/100)

    Стоп подтягивается только вверх (для лонга) / вниз (для шорта)
    с шагом step_pct% от текущего экстремума.

    Returns dict с результатами сделки.
    """
    n           = len(closes)
    entry_price = closes[entry_idx]
    is_long     = (direction == "UP")

    # Инициализация
    extreme     = entry_price
    stop        = entry_price * (1 - trail_pct / 100) if is_long \
                  else entry_price * (1 + trail_pct / 100)

    exit_price  = None
    exit_reason = None
    exit_idx    = None

    bars_held = 0
    peak_pct  = 0.0   # макс. профит в % за время удержания

    for i in range(entry_idx + 1, min(entry_idx + 1 + max_bars, n)):
        bars_held += 1
        lo = lows[i]
        hi = highs[i]
        cl = closes[i]

        if is_long:
            # Новый максимум → подтягиваем стоп
            if hi > extreme + extreme * step_pct / 100:
                extreme = hi
                new_stop = extreme * (1 - trail_pct / 100)
                if new_stop > stop:
                    stop = new_stop
            # Пробой стопа (лоу коснулся)
            if lo <= stop:
                exit_price  = stop
                exit_reason = "trailing_stop"
                exit_idx    = i
                break
            peak_pct = max(peak_pct, (hi - entry_price) / entry_price * 100)
        else:
            # SHORT
            if lo < extreme - extreme * step_pct / 100:
                extreme = lo
                new_stop = extreme * (1 + trail_pct / 100)
                if new_stop < stop:
                    stop = new_stop
            if hi >= stop:
                exit_price  = stop
                exit_reason = "trailing_stop"
                exit_idx    = i
                break
            peak_pct = max(peak_pct, (entry_price - lo) / entry_price * 100)

    if exit_price is None:
        exit_price  = closes[min(entry_idx + max_bars, n - 1)]
        exit_reason = "max_bars"
        exit_idx    = min(entry_idx + max_bars, n - 1)

    # PnL до и после комиссии
    if is_long:
        pnl_gross = (exit_price - entry_price) / entry_price * 100
    else:
        pnl_gross = (entry_price - exit_price) / entry_price * 100

    pnl_net = pnl_gross - COMMISSION_ROUND * 100

    return {
        "entry_price":  round(entry_price,  6),
        "exit_price":   round(exit_price,   6),
        "exit_reason":  exit_reason,
        "bars_held":    bars_held,
        "pnl_gross_pct": round(pnl_gross, 4),
        "pnl_net_pct":   round(pnl_net,   4),
        "peak_pct":      round(peak_pct,   4),
        "trail_stop_pct": trail_pct,
        "commission_pct": round(COMMISSION_ROUND * 100, 4),
    }


# ═══════════════════════════════════════════════════════
# 6. ДЕТЕКТОР КАСАНИЙ + СИМУЛЯТОР
# ═══════════════════════════════════════════════════════

def pct_penetration(price: float, level: float) -> float:
    if level == 0:
        return 0.0
    return abs(price - level) / level * 100.0


def detect_and_trade(
    df:         pd.DataFrame,
    level_col:  str,
    tf_min:     int,
    tf_label:   str,
    level_idx:  int,
    total_lvls: int,
) -> list[dict]:
    events = []
    if level_col not in df.columns:
        return events

    parts = level_col.split('_')
    try:
        period = int(parts[1])
    except (IndexError, ValueError):
        return events

    std_col = f'std_{period}'
    if std_col not in df.columns:
        return events

    close  = df['close'].values
    high   = df['high'].values
    low    = df['low'].values
    level  = df[level_col].values
    std    = df[std_col].values
    ts     = df['timestamp'].values
    n      = len(df)

    touch_count = 0
    i = 0
    while i < n:
        lv = level[i]
        sd = std[i]

        if np.isnan(lv) or np.isnan(sd) or sd == 0:
            i += 1
            continue

        # Касание
        if low[i] <= lv <= high[i]:
            touch_start = i
            j = i
            while j < n and not np.isnan(level[j]) and low[j] <= level[j] <= high[j]:
                j += 1
            touch_end = j - 1
            touch_dur_candles = touch_end - touch_start + 1
            touch_dur_min     = touch_dur_candles * tf_min

            max_pen_pct = max(
                pct_penetration(close[k], level[k])
                for k in range(touch_start, touch_end + 1)
                if not np.isnan(level[k])
            )

            after = touch_end + 1
            if after >= n:
                i = j
                continue

            cl_after = close[after]
            lv_after = level[after] if not np.isnan(level[after]) else lv

            if cl_after > lv_after + BOUNCE_THRESHOLD_STD * sd:
                direction = 'UP'
            elif cl_after < lv_after - BOUNCE_THRESHOLD_STD * sd:
                direction = 'DOWN'
            else:
                i = j
                continue

            # Горизонты без торговли
            fwd = {}
            for h in FORWARD_HORIZONS_MIN:
                hc = max(1, round(h / tf_min))
                ti = after + hc
                if ti < n:
                    ep = close[after]
                    xp = close[ti]
                    fwd[f'dist_{h}min_pct'] = round((xp - ep) / ep * 100, 4)
                else:
                    fwd[f'dist_{h}min_pct'] = np.nan

            # Симуляция следящего стопа
            trade = simulate_trailing_stop(
                closes=close, highs=high, lows=low,
                entry_idx=after, direction=direction
            )

            touch_count += 1
            event = {
                'timestamp':              pd.Timestamp(ts[touch_start]),
                'tf_min':                 tf_min,
                'level_col':              level_col,
                'ma_period':              period,
                'touch_duration_candles': touch_dur_candles,
                'touch_duration_min':     touch_dur_min,
                'max_penetration_pct':    round(max_pen_pct, 4),
                'level_value':            round(float(lv), 6),
                'std_value':              round(float(sd), 6),
                'close_at_touch':         round(float(close[touch_start]), 6),
                'close_after_bounce':     round(float(cl_after), 6),
                'bounce_direction':       direction,
                **fwd,
                **{f'trail_{k}': v for k, v in trade.items()},
            }
            events.append(event)
            i = after + 1
        else:
            i += 1

    return events


# ═══════════════════════════════════════════════════════
# 7. ОСНОВНОЙ АНАЛИЗАТОР
# ═══════════════════════════════════════════════════════

def analyze(
    df_1min:    pd.DataFrame,
    timeframes: Optional[list[int]] = None,
    output_csv: str = 'potential_trades.csv',
) -> pd.DataFrame:

    if timeframes is None:
        timeframes = TIMEFRAMES

    t0 = time.time()
    log_header("MA STRATEGY ANALYZER  ·  Trailing Stop Edition")
    log_stat("Комиссия вход",     f"{COMMISSION_ENTRY*100:.2f}%")
    log_stat("Комиссия выход",    f"{COMMISSION_EXIT*100:.2f}%")
    log_stat("Комиссия круговая", f"{COMMISSION_ROUND*100:.2f}%")
    log_stat("Следящий стоп",     f"{TRAILING_STOP_PCT:.1f}%")
    log_stat("Шаг подтяжки",      f"{TRAILING_STEP_PCT:.1f}%")
    log_stat("МА периоды",        str(MA_PERIODS))
    log_stat("Тайм-фреймы (мин)", str(timeframes))

    all_events = []

    for tf in timeframes:
        log_section(f"TF = {tf} min")

        # ── Ресемплинг ─────────────────────────────────────────
        t1 = time.time()
        if tf == 1:
            df_tf = df_1min.copy()
            df_tf['timestamp'] = pd.to_datetime(df_tf['timestamp'])
            df_tf = df_tf.sort_values('timestamp').reset_index(drop=True)
            log_info(f"TF=1min — данные без ресемплинга, строк: {len(df_tf):,}")
        else:
            try:
                df_tf = custom_TF_prepair(df_1min, tf)
                log_info(f"Ресемплинг TF={tf}min: {len(df_tf):,} свечей  "
                          f"({time.time()-t1:.2f}s)")
            except Exception as e:
                log_warn(f"Пропускаем TF={tf}min — {e}")
                continue

        min_needed = max(MA_PERIODS)
        if len(df_tf) < min_needed:
            log_skip(f"Недостаточно данных ({len(df_tf)} < {min_needed} свечей), пропускаем")
            continue

        # ── Индикаторы ─────────────────────────────────────────
        t2 = time.time()
        log_info(f"Считаем {len(MA_PERIODS)} МА + облака волатильности ...")
        df_tf = prepare_indicators(df_tf)
        log_ok(f"Индикаторы готовы  ({time.time()-t2:.2f}s)")

        # ── Детекция ───────────────────────────────────────────
        level_cols = get_level_columns(df_tf)
        total_lvls = len(level_cols)
        log_info(f"Анализируем {total_lvls} уровней (МА + границы облаков) ...")

        tf_events = []
        for li, lc in enumerate(level_cols):
            events = detect_and_trade(df_tf, lc, tf, f"TF{tf}", li, total_lvls)
            tf_events.extend(events)
            if (li + 1) % max(1, total_lvls // 10) == 0 or li == total_lvls - 1:
                log_progress(li + 1, total_lvls, lc)

        all_events.extend(tf_events)

        # ── Статистика TF ──────────────────────────────────────
        if tf_events:
            pnls = [e['trail_pnl_net_pct'] for e in tf_events]
            wins = [p for p in pnls if p > 0]
            log_ok(f"TF={tf}min: сделок={len(tf_events):,}  "
                   f"выигрышных={len(wins):,} ({len(wins)/len(pnls)*100:.1f}%)  "
                   f"avg PnL={np.mean(pnls):.3f}%  "
                   f"({time.time()-t1:.1f}s)")
        else:
            log_skip(f"TF={tf}min: касаний/отбитий не найдено")

    # ── Итог ───────────────────────────────────────────────────
    log_section("Финальная обработка")

    if not all_events:
        log_warn("Событий не найдено — проверьте данные и параметры")
        return pd.DataFrame()

    result = pd.DataFrame(all_events).sort_values('timestamp').reset_index(drop=True)

    # Глобальная статистика
    pnls_all = result['trail_pnl_net_pct'].dropna()
    wins_all  = pnls_all[pnls_all > 0]
    log_stat("Всего потенциальных сделок", f"{len(result):,}")
    log_stat("Выигрышных (net PnL > 0)",   f"{len(wins_all):,} ({len(wins_all)/len(pnls_all)*100:.1f}%)")
    log_stat("Средний net PnL",             f"{pnls_all.mean():.4f}%")
    log_stat("Медианный net PnL",           f"{pnls_all.median():.4f}%")
    log_stat("Макс. net PnL",               f"{pnls_all.max():.4f}%")
    log_stat("Мин. net PnL",                f"{pnls_all.min():.4f}%")
    log_stat("Общее время",                 f"{time.time()-t0:.1f}s")

    result.to_csv(output_csv, index=False)
    log_ok(f"Сохранено → {output_csv}")

    return result


# ═══════════════════════════════════════════════════════
# 8. СВОДНАЯ СТАТИСТИКА
# ═══════════════════════════════════════════════════════

def summarize(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()

    dist_cols = [c for c in trades.columns if c.startswith('dist_')]
    trail_cols = [c for c in trades.columns if c.startswith('trail_') and 'pnl' in c]

    agg = {
        'touch_duration_min':   ['count', 'mean'],
        'max_penetration_pct':  'mean',
    }
    for dc in dist_cols + trail_cols:
        agg[dc] = 'mean'

    summary = trades.groupby(['tf_min', 'level_col', 'bounce_direction']).agg(agg)
    summary.columns = ['_'.join(c).strip('_') if isinstance(c, tuple) else c
                       for c in summary.columns]
    summary = summary.rename(columns={
        'touch_duration_min_count': 'n_trades',
        'touch_duration_min_mean':  'avg_touch_min',
        'max_penetration_pct_mean': 'avg_penetration_pct',
    })
    return summary.reset_index()


# ═══════════════════════════════════════════════════════
# 9. ТОЧКА ВХОДА
# ═══════════════════════════════════════════════════════

if __name__ == '__main__':
    DATA_PATH = '\Raw_Data\BYBIT_BTCUSDT_LINEAR_2020_2026.csv'    # ← ЗАМЕНИТЕ на реальный путь

    log_header("ЗАГРУЗКА ДАННЫХ")
    log_info(f"Файл: {DATA_PATH}")
    df_raw = pd.read_csv(DATA_PATH)
    log_ok(f"Загружено строк: {len(df_raw):,}")
    log_stat("Период", f"{df_raw['timestamp'].min()} → {df_raw['timestamp'].max()}")

    trades = analyze(
        df_1min    = df_raw,
        timeframes = TIMEFRAMES,
        output_csv = 'potential_trades.csv',
    )

    if not trades.empty:
        log_header("СВОДНАЯ СТАТИСТИКА")
        stats = summarize(trades)
        stats.to_csv('summary_stats.csv', index=False)
        log_ok("summary_stats.csv сохранён")

        top10 = stats.sort_values('n_trades', ascending=False).head(10)
        print(f"\n{BOLD}{CYAN}  Топ-10 уровней по количеству сделок:{RESET}")
        print(top10.to_string(index=False))
