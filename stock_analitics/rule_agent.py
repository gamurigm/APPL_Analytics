"""
rule_agent.py - VERSIÓN MEJORADA
Reglas optimizadas basadas en análisis visual de patrones de precio.
Estrategia: Mean Reversion + MACD Confirmation + Multi-Timeframe Filter
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Tuple, Dict


def lwma(series: pd.Series, window: int) -> pd.Series:
    def _wma(x):
        m = len(x)
        if m == 0:
            return np.nan
        weights = np.arange(1, m + 1)
        return float(np.dot(x, weights) / weights.sum())
    return series.rolling(window, min_periods=1).apply(_wma, raw=True)


def apply_rules(price_series: pd.Series, macd_thr_factor: float = 0.25, sma_proximity: float = 0.03) -> pd.DataFrame:
    """
    REGLAS MEJORADAS BASADAS EN ANÁLISIS VISUAL:
    
    LONG (Comprar): 
    - Precio en zona de sobreventa (debajo EMA54 Y cerca LWMA144)
    - MACD girando alcista desde territorio negativo
    - Precio rebotando desde mínimos locales
    - Distancia mínima entre precio y medias móviles
    
    SHORT (Vender):
    - MACD girando bajista desde territorio positivo  
    - Precio en máximos locales o rechazos
    - Cruce de medias móviles como resistencia dinámica
    """

    df = pd.DataFrame({'close': price_series}).copy()

    # Medias móviles
    df['lwma_14'] = lwma(df['close'], 14)
    df['lwma_144'] = lwma(df['close'], 144)
    df['sma_400'] = df['close'].rolling(window=400, min_periods=1).mean()
    df['ema_54'] = df['close'].ewm(span=54, adjust=False, min_periods=1).mean()
    df['ema_21'] = df['close'].ewm(span=21, adjust=False, min_periods=1).mean()  # Nueva: para momentum rápido

    # MACD
    ema_12 = df['close'].ewm(span=12, adjust=False, min_periods=1).mean()
    ema_26 = df['close'].ewm(span=26, adjust=False, min_periods=1).mean()
    df['macd'] = ema_12 - ema_26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False, min_periods=1).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']

    # Detectar cruces MACD
    macd_diff = df['macd'] - df['macd_signal']
    macd_sign = np.sign(macd_diff).fillna(0)
    macd_sign_prev = macd_sign.shift(1).fillna(0)

    cross_up = (macd_sign == 1) & (macd_sign_prev <= 0)
    cross_down = (macd_sign == -1) & (macd_sign_prev >= 0)

    # Métricas adicionales
    df['macd_diff'] = macd_diff
    df['macd_strength'] = macd_diff.abs()
    
    # Pendientes de medias móviles
    df['ema54_slope'] = df['ema_54'].pct_change(3).fillna(0)
    df['ema21_slope'] = df['ema_21'].pct_change(2).fillna(0)
    df['lwma144_slope'] = df['lwma_144'].pct_change(5).fillna(0)
    df['sma400_slope'] = df['sma_400'].pct_change(10).fillna(0)
    
    # Distancia precio vs medias (normalizado)
    df['dist_ema54'] = (df['close'] - df['ema_54']) / df['ema_54']
    df['dist_lwma144'] = (df['close'] - df['lwma_144']) / df['lwma_144']
    df['dist_sma400'] = (df['close'] - df['sma_400']) / df['sma_400']
    
    # Momentum de precio
    df['price_momentum_3'] = df['close'].pct_change(3).fillna(0)
    df['price_momentum_5'] = df['close'].pct_change(5).fillna(0)
    
    # Mínimos y máximos locales (5 períodos)
    df['local_min'] = df['close'].rolling(5, center=True).min()
    df['local_max'] = df['close'].rolling(5, center=True).max()
    df['is_near_local_min'] = (df['close'] <= df['local_min'] * 1.02)
    df['is_near_local_max'] = (df['close'] >= df['local_max'] * 0.98)

    # Estado MACD
    df['rule_signal'] = 0
    df.loc[macd_diff > 0, 'rule_signal'] = 1
    df.loc[macd_diff < 0, 'rule_signal'] = -1

    # Umbral dinámico de MACD
    macd_std = df['macd_strength'].rolling(50).std().fillna(df['macd_strength'].std())
    macd_thr = macd_std * macd_thr_factor

    # =====================================================
    # SEÑALES DE ENTRADA MEJORADAS
    # =====================================================
    df['entry_signal'] = 0

    # --- CONDICIONES LONG (BUY) ---
    # Basado en patrones observados: comprar en pullbacks/mínimos con confirmación MACD
    long_condition = (
        # 1. MACD debe girar alcista (cruce o ya positivo con momentum)
        (cross_up | ((df['macd'] > df['macd_signal']) & (df['macd_hist'] > df['macd_hist'].shift(1)))) &

        # 2. Precio en zona de sobreventa (debajo o cerca de soporte)
        (
            (df['close'] < df['ema_54'] * 1.02) |
            (df['dist_lwma144'] <= 0.04) |
            (df['is_near_local_min'] & (df['macd_hist'] > -0.5))
        ) &

        # 3. Confirmación de momentum mejorando
        (
            (df['price_momentum_3'] > -0.03) |
            (df['ema21_slope'] > -0.005)
        ) &

        # 4. MACD con suficiente fuerza (evitar ruido)
        ((df['macd_strength'] >= macd_thr * 0.6) | (df['macd'] > -1.0))
    )

    df.loc[long_condition, 'entry_signal'] = 1

    # --- CONDICIONES SHORT (SELL) ---
    # Basado en patrones observados: vender en rechazos/máximos con confirmación MACD
    # Avoid selling into strength: require price at or below EMA54 and LWMA144
    not_above_fast_mas = (df['close'] <= df['ema_54']) & (df['close'] <= df['lwma_144'])

    # Require clear long-term downtrend: SMA400 slope negative AND price below SMA400
    sma400_down = (df['sma400_slope'] < 0) & (df['close'] < df['sma_400'])
    short_condition = (
        # 1. MACD debe girar bajista (cruce o ya negativo con momentum bajista)
        (cross_down | ((df['macd'] < df['macd_signal']) & (df['macd_hist'] < df['macd_hist'].shift(1)))) &

        # 2. Precio en zona de sobrecompra (rechazo), pero evitar señales cuando precio está por encima de medias rápidas
        (
            ((df['close'] > df['ema_54'] * 0.99) |
             (df['dist_lwma144'] >= -0.03) |
             (df['is_near_local_max'] & (df['macd_hist'] < 0.5)))
            & not_above_fast_mas
        ) &

        # 3. Confirmación de momentum deteriorándose
        (
            (df['price_momentum_3'] < 0.03) |
            (df['ema21_slope'] < 0.005)
        ) &

        # 4. MACD con suficiente fuerza
        ((df['macd_strength'] >= macd_thr * 0.6) | (df['macd'] < 1.0)) &

        # 5. Requerir contexto de tendencia bajista de largo plazo
        sma400_down
    )

    df.loc[short_condition, 'entry_signal'] = -1

    # =====================================================
    # SEÑALES DE SALIDA MEJORADAS
    # =====================================================
    df['exit_signal'] = 0
    
    # Exit LONG: MACD girando bajista O precio rompiendo soportes
    exit_long = (
        cross_down |  # MACD cruza bajista
        ((df['close'] < df['lwma_144'] * 0.97) & (df['rule_signal'].shift(1) == 1))  # Rompe LWMA144
    )
    df.loc[exit_long, 'exit_signal'] = 1
    
    # Exit SHORT: MACD girando alcista O precio rompiendo resistencias
    exit_short = (
        cross_up |  # MACD cruza alcista
        ((df['close'] > df['lwma_144'] * 1.03) & (df['rule_signal'].shift(1) == -1))  # Rompe LWMA144
    )
    df.loc[exit_short, 'exit_signal'] = -1

    final_cols = [
        'close', 'lwma_14', 'ema_21', 'ema_54', 'lwma_144', 'sma_400', 
        'macd', 'macd_signal', 'macd_hist', 'rule_signal', 'entry_signal', 'exit_signal'
    ]
    return df.reindex(columns=final_cols).copy()


def backtest_rules(signals_df: pd.DataFrame) -> Tuple[pd.Series, Dict[str, float]]:
    """Backtest usando señales explícitas de entrada/salida."""
    df = signals_df.copy()
    if 'entry_signal' not in df.columns:
        df['entry_signal'] = 0
    if 'exit_signal' not in df.columns:
        df['exit_signal'] = 0

    df['price_change'] = df['close'].diff()

    n = len(df)
    pos_array = np.zeros(n, dtype=int)
    current_pos = 0
    
    for i in range(n):
        pos_array[i] = current_pos
        entry = int(df['entry_signal'].iat[i]) if not pd.isna(df['entry_signal'].iat[i]) else 0
        exit_sig = int(df['exit_signal'].iat[i]) if not pd.isna(df['exit_signal'].iat[i]) else 0

        # Procesar salidas primero
        if exit_sig == 1 and current_pos == 1:
            current_pos = 0
        elif exit_sig == -1 and current_pos == -1:
            current_pos = 0

        # Procesar entradas
        if entry == 1:
            current_pos = 1
        elif entry == -1:
            current_pos = -1

    df['position'] = pd.Series(pos_array, index=df.index)
    df['pnl_daily'] = df['position'] * df['price_change']
    df['pnl_cum'] = df['pnl_daily'].cumsum().fillna(0)

    # Extraer trades
    pos = df['position']
    prev = pos.shift(1).fillna(0)
    entry_mask = (pos != 0) & (prev == 0)
    exit_mask = (pos == 0) & (prev != 0)
    entry_idxs = list(df.index[entry_mask])
    exit_idxs = list(df.index[exit_mask])

    trades = []
    ei = 0
    xi = 0
    while ei < len(entry_idxs):
        entry_idx = entry_idxs[ei]
        entry_pos_value = int(df.at[entry_idx, 'position'])
        entry_price = float(df.at[entry_idx, 'close'])
        
        exit_price = None
        while xi < len(exit_idxs) and exit_idxs[xi] <= entry_idx:
            xi += 1
        if xi < len(exit_idxs):
            exit_idx = exit_idxs[xi]
            exit_price = float(df.at[exit_idx, 'close'])
            xi += 1
        else:
            exit_price = float(df['close'].iloc[-1])

        pnl = entry_pos_value * (exit_price - entry_price)
        trades.append(pnl)
        ei += 1

    num_trades = len(trades)
    wins = [t for t in trades if t > 0]
    win_rate = (len(wins) / num_trades) if num_trades > 0 else 0.0
    total_pnl = float(df['pnl_daily'].sum())
    avg_trade = float(np.mean(trades)) if num_trades > 0 else 0.0

    metrics = {
        'total_pnl': total_pnl,
        'num_trades': num_trades,
        'win_rate': win_rate,
        'avg_trade_pnl': avg_trade,
        'num_entries': int(len(entry_idxs)),
        'open_trade_at_end': bool(df['position'].iloc[-1] != 0)
    }

    return df['pnl_cum'], metrics


def run_agent(price_series: pd.Series, start_idx: int = 0, end_idx: int | None = None, **kwargs) -> Tuple[pd.DataFrame, pd.Series, Dict[str, float]]:
    """Ejecutar agente con reglas mejoradas."""
    try:
        if end_idx is None:
            price_slice = price_series.iloc[start_idx:]
        else:
            price_slice = price_series.iloc[start_idx:end_idx]
    except Exception:
        price_slice = price_series

    macd_thr_factor_kw = kwargs.get('macd_thr_factor', 0.25)
    sma_proximity_kw = kwargs.get('sma_proximity', 0.03)
    df = apply_rules(price_slice, macd_thr_factor=macd_thr_factor_kw, sma_proximity=sma_proximity_kw)

    try:
        n_entry_signals = int((df.get('entry_signal', 0) != 0).sum())
        n_exit_signals = int((df.get('exit_signal', 0) != 0).sum())
        n_macd_cross_up = int(((df.get('macd', 0) - df.get('macd_signal', 0)) > 0).sum())
        n_macd_cross_down = int(((df.get('macd', 0) - df.get('macd_signal', 0)) < 0).sum())
    except Exception:
        n_entry_signals = n_exit_signals = n_macd_cross_up = n_macd_cross_down = 0

    n_positions = kwargs.get('n_positions')
    min_hold = kwargs.get('min_hold', 2)
    max_hold = kwargs.get('max_hold', 12)
    # allow extending holds (user request: "holdea mas")
    hold_more = int(kwargs.get('hold_more', 0))
    if hold_more > 0:
        min_hold = max(1, min_hold + hold_more)
        max_hold = max(min_hold, max_hold + hold_more)
    # If user requests longer holding, enforce minimum/maximum hold limits
    if kwargs.get('hold_more', False):
        min_hold = max(min_hold, 5)
        max_hold = max(max_hold, 20)
    seed = kwargs.get('seed', None)
    stop_buffer_pct = kwargs.get('stop_buffer_pct', 0.005)
    use_atr_stop = kwargs.get('use_atr_stop', True)
    atr_multiplier = kwargs.get('atr_multiplier', 2.0)
    risk_reward_ratio = kwargs.get('risk_reward_ratio', 2.0)
    hold_until_indicator = kwargs.get('hold_until_indicator', False)
    # indicator exit settings
    indicator_min_profit_pct = float(kwargs.get('indicator_min_profit_pct', 0.001))  # 0.1% default
    indicator_persist = int(kwargs.get('indicator_persist', 2))
    adaptive_rr = bool(kwargs.get('adaptive_rr', False))

    if n_positions is not None:
        trades_df, pnl_cum_series, metrics = generate_trades_from_signals(
            df, n_positions=n_positions, min_hold=min_hold, max_hold=max_hold, seed=seed, 
            stop_buffer_pct=stop_buffer_pct, use_atr_stop=use_atr_stop, 
            atr_multiplier=atr_multiplier, risk_reward_ratio=risk_reward_ratio,
            hold_until_indicator=hold_until_indicator,
            indicator_min_profit_pct=indicator_min_profit_pct,
            indicator_persist=indicator_persist,
            adaptive_rr=adaptive_rr
        )
        
        try:
            trades_df['entry_date'] = pd.to_datetime(trades_df['entry_date'])
            trades_df['exit_date'] = pd.to_datetime(trades_df['exit_date'])
        except Exception:
            pass
        
        try:
            pos_series = pd.Series(0, index=df.index)
            for _, t in trades_df.iterrows():
                ed = t['entry_date']
                xd = t['exit_date']
                dirn = int(t.get('direction_num', 1))
                try:
                    mask = (df.index >= pd.to_datetime(ed)) & (df.index <= pd.to_datetime(xd))
                    pos_series.loc[mask] = dirn
                except Exception:
                    try:
                        s_i = df.index.get_loc(ed)
                        e_i = df.index.get_loc(xd)
                        pos_series.iloc[s_i:e_i+1] = dirn
                    except Exception:
                        continue
            df['position'] = pos_series
        except Exception:
            pass
        
        metrics['trades_df'] = trades_df
        metrics.setdefault('diagnostics', {})
        metrics['diagnostics'].update({
            'n_entry_signals': int(n_entry_signals),
            'n_exit_signals': int(n_exit_signals),
            'n_macd_pos': int(n_macd_cross_up),
            'n_macd_neg': int(n_macd_cross_down)
        })
        return df, pnl_cum_series, metrics

    pnl_cum, metrics = backtest_rules(df)
    metrics.setdefault('diagnostics', {})
    metrics['diagnostics'].update({
        'n_entry_signals': int(n_entry_signals),
        'n_exit_signals': int(n_exit_signals),
        'n_macd_pos': int(n_macd_cross_up),
        'n_macd_neg': int(n_macd_cross_down)
    })
    return df, pnl_cum, metrics


def generate_trades_from_signals(
    signals_df: pd.DataFrame, 
    n_positions: int = 30, 
    min_hold: int = 2, 
    max_hold: int = 12, 
    seed: int | None = None, 
    stop_buffer_pct: float = 0.005, 
    use_atr_stop: bool = True, 
    atr_multiplier: float = 2.0,
    risk_reward_ratio: float = 2.0,
    hold_until_indicator: bool = False,
    indicator_min_profit_pct: float = 0.001,
    indicator_persist: int = 2,
    adaptive_rr: bool = False
) -> Tuple[pd.DataFrame, pd.Series, Dict[str, float]]:
    """Generar trades con Risk-Reward 1:2+ usando señales del agente."""
    rs = np.random.RandomState(seed)
    df = signals_df.copy()
    
    if 'position' not in df.columns and ('entry_signal' in df.columns or 'exit_signal' in df.columns):
        try:
            pos_list = []
            cur_pos = 0
            for _idx, row in df.iterrows():
                entry = int(row.get('entry_signal', 0) or 0)
                exit_sig = int(row.get('exit_signal', 0) or 0)
                if exit_sig == 1 and cur_pos == 1:
                    cur_pos = 0
                elif exit_sig == -1 and cur_pos == -1:
                    cur_pos = 0
                if entry == 1:
                    cur_pos = 1
                elif entry == -1:
                    cur_pos = -1
                pos_list.append(cur_pos)
            df['position'] = pd.Series(pos_list, index=df.index)
        except Exception:
            df['position'] = 0
    
    dates = df.index
    closes = df['close']

    # ATR para stops dinámicos
    if use_atr_stop:
        df['true_range'] = df['close'].diff().abs().fillna(0)
        df['atr_14'] = df['true_range'].rolling(window=14, min_periods=1).mean()
    else:
        df['atr_14'] = 0.0

    # Seleccionar candidatos de entrada
    candidates = []
    if 'entry_signal' in df.columns and df['entry_signal'].abs().sum() > 0:
        candidates = list(df.index[df['entry_signal'] != 0])
    elif 'rule_signal' in df.columns:
        macd_diff = (df['macd'] - df['macd_signal']).abs()
        thr = max(0.0, macd_diff.std() * 0.5)
        candidates = list(df.index[(df['rule_signal'] != 0) & (macd_diff >= thr)])
    
    if len(candidates) == 0:
        candidates = list(dates)

    # Balance LONG/SHORT
    longs = []
    shorts = []
    if 'entry_signal' in df.columns and df['entry_signal'].abs().sum() > 0:
        longs = list(df.index[df['entry_signal'] == 1])
        shorts = list(df.index[df['entry_signal'] == -1])
    else:
        if 'rule_signal' in df.columns:
            longs = list(df.index[df['rule_signal'] == 1])
            shorts = list(df.index[df['rule_signal'] == -1])

    selected = []
    half = n_positions // 2
    n_long_want = half
    n_short_want = n_positions - n_long_want

    if len(longs) > 0:
        n_long_take = min(len(longs), n_long_want)
        if len(longs) >= n_long_take:
            idxs = rs.choice(len(longs), size=n_long_take, replace=False)
            selected += [longs[i] for i in idxs]
    
    if len(shorts) > 0:
        n_short_take = min(len(shorts), n_short_want)
        if len(shorts) >= n_short_take:
            idxs = rs.choice(len(shorts), size=n_short_take, replace=False)
            selected += [shorts[i] for i in idxs]

    if len(selected) < n_positions:
        remaining_needed = n_positions - len(selected)
        remaining_candidates = [d for d in (longs + shorts) if d not in selected]
        if len(remaining_candidates) >= remaining_needed:
            idxs = rs.choice(len(remaining_candidates), size=remaining_needed, replace=False)
            selected += [remaining_candidates[i] for i in idxs]
        else:
            selected += remaining_candidates
            still_needed = n_positions - len(selected)
            available = [d for d in dates if d not in selected]
            if len(available) >= still_needed:
                idxs = rs.choice(len(available), size=still_needed, replace=False)
                selected += [available[i] for i in idxs]
            else:
                extra = list(rs.choice(dates, size=still_needed, replace=True))
                selected += extra

    seen = set()
    unique_selected = []
    for d in selected:
        if d not in seen:
            unique_selected.append(d)
            seen.add(d)
    
    if len(unique_selected) < n_positions:
        needed = n_positions - len(unique_selected)
        avail = [d for d in dates if d not in seen]
        if len(avail) >= needed:
            idxs = rs.choice(len(avail), size=needed, replace=False)
            unique_selected += [avail[i] for i in idxs]
        else:
            unique_selected += list(rs.choice(dates, size=needed, replace=True))
    
    selected = sorted(unique_selected[:n_positions])

    # Construir trades con TP/SL
    trades = []
    for entry_date in sorted(selected):
        try:
            entry_pos = dates.get_loc(entry_date)
        except Exception:
            entry_pos = int(np.searchsorted(dates, entry_date))

        hold_days = int(rs.randint(min_hold, max_hold + 1))
        exit_pos = min(entry_pos + hold_days, len(dates) - 1)
        exit_date = dates[exit_pos]

        entry_price = float(closes.iloc[entry_pos])
        exit_price = float(closes.iloc[exit_pos])

        # Determinar dirección
        if 'entry_signal' in df.columns and entry_date in df.index and df.at[entry_date, 'entry_signal'] != 0:
            direction_num = int(df.at[entry_date, 'entry_signal'])
        elif 'rule_signal' in df.columns and entry_date in df.index:
            direction_num = int(df.at[entry_date, 'rule_signal'])
        elif 'position' in df.columns and entry_date in df.index:
            direction_num = int(df.at[entry_date, 'position'])
        else:
            direction_num = int(rs.choice([1, -1]))
        
        # Calcular Stop Loss
        stop_price = None
        if use_atr_stop and entry_date in df.index:
            atr_val = float(df.at[entry_date, 'atr_14']) if 'atr_14' in df.columns else 0.0
            if atr_val and atr_multiplier and atr_multiplier > 0:
                if direction_num == 1:
                    stop_price = entry_price - (atr_val * atr_multiplier)
                else:
                    stop_price = entry_price + (atr_val * atr_multiplier)
        elif 'ema_54' in df.columns and entry_date in df.index:
            stop_price = float(df.at[entry_date, 'ema_54'])
            if stop_buffer_pct and stop_buffer_pct > 0:
                if direction_num == 1:
                    stop_price = stop_price * (1.0 - stop_buffer_pct)
                else:
                    stop_price = stop_price * (1.0 + stop_buffer_pct)
        
        if stop_price is None:
            if direction_num == 1:
                stop_price = entry_price * 0.985
            else:
                stop_price = entry_price * 1.015
        
        # Calcular Take Profit (RR ratio)
        risk = abs(entry_price - stop_price)
        rr = float(risk_reward_ratio)
        # adaptive RR based on recent volatility (ATR relative to price)
        if adaptive_rr and 'atr_14' in df.columns:
            try:
                window_atr = df['atr_14'].rolling(50, min_periods=1).mean()
                recent_atr = float(window_atr.iloc[entry_pos]) if entry_pos < len(window_atr) else float(window_atr.iloc[-1])
                recent_price_mean = float(df['close'].rolling(50, min_periods=1).mean().iloc[entry_pos]) if entry_pos < len(df) else float(df['close'].rolling(50, min_periods=1).mean().iloc[-1])
                vol_ratio = (recent_atr / (recent_price_mean + 1e-9))
                rr = max(1.0, min(4.0, rr * (1.0 + 0.5 * vol_ratio)))
            except Exception:
                rr = float(risk_reward_ratio)

        if direction_num == 1:
            take_profit_price = entry_price + (risk * rr)
        else:
            take_profit_price = entry_price - (risk * rr)
        
        # Walk-forward para detectar TP/SL
        stop_hit = False
        tp_hit = False
        exit_reason = 'time'
        
        # Precompute macd cross for indicator exits
        macd_diff_series = (df['macd'] - df['macd_signal']).abs() if 'macd' in df.columns and 'macd_signal' in df.columns else None
        macd_sign = None
        if macd_diff_series is not None:
            macd_sign = np.sign(df['macd'] - df['macd_signal']).fillna(0)
        
        for j in range(entry_pos + 1, len(dates)):
            if j < entry_pos + min_hold:
                continue
            price_j = float(closes.iloc[j])
            date_j = dates[j]

            # Stop loss always applies
            if direction_num == 1 and price_j <= stop_price:
                exit_pos = j
                exit_date = date_j
                exit_price = stop_price
                stop_hit = True
                exit_reason = 'stop_loss'
                break
            if direction_num == -1 and price_j >= stop_price:
                exit_pos = j
                exit_date = date_j
                exit_price = stop_price
                stop_hit = True
                exit_reason = 'stop_loss'
                break

            # If not holding until indicator, allow TP triggers
            if not hold_until_indicator:
                if direction_num == 1 and price_j >= take_profit_price:
                    exit_pos = j
                    exit_date = date_j
                    exit_price = take_profit_price
                    tp_hit = True
                    exit_reason = 'take_profit'
                    break
                if direction_num == -1 and price_j <= take_profit_price:
                    exit_pos = j
                    exit_date = date_j
                    exit_price = take_profit_price
                    tp_hit = True
                    exit_reason = 'take_profit'
                    break

            # Indicator-based exit (explicit exit_signal preferred)
            try:
                if 'exit_signal' in df.columns and date_j in df.index and int(df.at[date_j, 'exit_signal']) != 0:
                    sig = int(df.at[date_j, 'exit_signal'])
                    if sig == -direction_num or sig != 0:
                        # require persistence to avoid single-bar false exits
                        persist_ok = True
                        if indicator_persist > 1 and j - (indicator_persist - 1) >= 0:
                            persist_ok = all(int(df.at[df.index[k], 'exit_signal']) == sig for k in range(j - (indicator_persist - 1), j + 1))

                        # avoid exiting early when we are only a small profit away
                        profit_pct = (price_j - entry_price) / entry_price * (1 if direction_num == 1 else -1)
                        profit_ok = True
                        if profit_pct > 0 and profit_pct < indicator_min_profit_pct:
                            profit_ok = False

                        if persist_ok and (profit_ok or profit_pct <= 0):
                            exit_pos = j
                            exit_date = date_j
                            exit_price = float(closes.iloc[j])
                            exit_reason = 'indicator_exit'
                            break
            except Exception:
                pass

            # MACD reversal: if macd sign flips against us
            if macd_sign is not None:
                try:
                    prev_sign = macd_sign.iloc[j-1] if j-1 >= 0 else macd_sign.iloc[j]
                    cur_sign = macd_sign.iloc[j]
                    if direction_num == 1 and cur_sign < prev_sign and cur_sign <= 0:
                        exit_pos = j
                        exit_date = date_j
                        exit_price = float(closes.iloc[j])
                        exit_reason = 'macd_rev'
                        break
                    if direction_num == -1 and cur_sign > prev_sign and cur_sign >= 0:
                        exit_pos = j
                        exit_date = date_j
                        exit_price = float(closes.iloc[j])
                        exit_reason = 'macd_rev'
                        break
                except Exception:
                    pass

            # If we allowed only up to initial hold and haven't found exit, break when beyond max_hold
            if j >= entry_pos + max_hold:
                exit_pos = j
                exit_date = date_j
                exit_price = float(closes.iloc[j])
                exit_reason = 'time'
                break

        pnl = direction_num * (exit_price - entry_price)
        realized_rr = abs(pnl / risk) if risk > 0 else 0.0

        trades.append({
            'entry_date': entry_date,
            'exit_date': exit_date,
            'entry_price': entry_price,
            'exit_price': exit_price,
            'direction': 'LONG' if direction_num == 1 else 'SHORT',
            'direction_num': int(direction_num),
            'pnl': float(pnl),
            'return_pct': (pnl / entry_price) * 100 if entry_price != 0 else 0,
            'hold_days': (exit_date - entry_date).days,
            'stop_hit': bool(stop_hit),
            'tp_hit': bool(tp_hit),
            'stop_price': float(stop_price),
            'take_profit_price': float(take_profit_price),
            'risk': float(risk),
            'realized_rr': float(realized_rr),
            'exit_reason': exit_reason
        })

    trades_df = pd.DataFrame(trades).sort_values('entry_date').reset_index(drop=True)

    # P&L acumulado por fecha de salida
    pnl_by_date = pd.Series(0.0, index=dates)
    for _, trade in trades_df.iterrows():
        pnl_by_date.loc[trade['exit_date']] += trade['pnl']
    realized_cum = pnl_by_date.cumsum()

    # Métricas mejoradas
    total_pnl = trades_df['pnl'].sum()
    num_trades = len(trades_df)
    winners = trades_df['pnl'] > 0
    win_rate = winners.mean() if len(trades_df) > 0 else 0
    avg_trade = trades_df['pnl'].mean() if len(trades_df) > 0 else 0
    
    # Métricas de Risk-Reward
    tp_trades = trades_df['tp_hit'].sum() if 'tp_hit' in trades_df.columns else 0
    stop_trades = trades_df['stop_hit'].sum() if 'stop_hit' in trades_df.columns else 0
    avg_rr = trades_df['realized_rr'].mean() if 'realized_rr' in trades_df.columns else 0
    
    # Profit Factor
    gross_profit = trades_df[trades_df['pnl'] > 0]['pnl'].sum() if len(trades_df[trades_df['pnl'] > 0]) > 0 else 0
    gross_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].sum()) if len(trades_df[trades_df['pnl'] < 0]) > 0 else 1
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0
    
    # Sharpe Ratio simplificado (basado en trades)
    if num_trades > 1:
        returns = trades_df['return_pct'].values
        sharpe = (returns.mean() / returns.std()) * np.sqrt(252 / max(1, trades_df['hold_days'].mean())) if returns.std() > 0 else 0
    else:
        sharpe = 0
    
    # Max Drawdown
    cumulative = realized_cum.values
    running_max = np.maximum.accumulate(cumulative)
    drawdown = (cumulative - running_max)
    max_dd = drawdown.min() if len(drawdown) > 0 else 0

    metrics = {
        'total_pnl': float(total_pnl),
        'num_trades': int(num_trades),
        'win_rate': float(win_rate),
        'avg_trade_pnl': float(avg_trade),
        'num_entries': int(trades_df.shape[0] if trades_df is not None else 0),
        'open_trade_at_end': False,
        'tp_hits': int(tp_trades),
        'stop_hits': int(stop_trades),
        'avg_realized_rr': float(avg_rr),
        'profit_factor': float(profit_factor),
        'target_rr': float(risk_reward_ratio),
        'sharpe_ratio': float(sharpe),
        'max_drawdown': float(max_dd)
    }

    return trades_df, realized_cum, metrics