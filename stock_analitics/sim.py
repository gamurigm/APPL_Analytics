"""
Simulador de Trading Interactivo - Streamlit
Ejecutar con: streamlit run simulador_trading.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objs as go
from plotly.subplots import make_subplots
from datetime import datetime
import io
import json

# Agent for rule-based signals
import rule_agent
import langraph_agent
import optimize_params_tf
try:
    import online_surrogate
    from online_surrogate import OnlineSurrogate, params_to_vector
    SURROGATE_AVAILABLE = True
except Exception:
    SURROGATE_AVAILABLE = False

# ============================================================================
# CONFIGURACIÓN DE PÁGINA
# ============================================================================
st.set_page_config(
    page_title="Simulador de Trading",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# TÍTULO Y DESCRIPCIÓN
# ============================================================================
st.title("📈 Simulador de Trading Interactivo")
st.markdown("""
Simula operaciones aleatorias de trading (LONG/SHORT) y analiza el P&L acumulado y la exposición.
Configura los parámetros en el panel lateral y presiona **'Ejecutar Simulación'**.
""")

# ============================================================================
# CARGA DE DATOS (PLACEHOLDER - ADAPTA SEGÚN TUS DATOS)
# ============================================================================
@st.cache_data
def load_data():
    """
    Carga los datos de precios.
    IMPORTANTE: Reemplaza esta función con tu fuente de datos real.
    """
    # Ejemplo: datos simulados para demostración
    # En tu caso real, carga desde CSV, base de datos, API, etc.
    
    # Opción 1: Cargar desde CSV
    # df = pd.read_csv('precios.csv', parse_dates=['date'], index_col='date')
    
    # Opción 2: Datos de ejemplo (eliminar esto en producción)
    dates = pd.date_range('2024-01-01', '2025-12-31', freq='D')
    np.random.seed(42)
    prices = 100 + np.cumsum(np.random.randn(len(dates)) * 2)
    df = pd.DataFrame({'close': prices}, index=dates)
    
    return df

# Cargar datos
try:
    df = load_data()
    price_series = df['close'].copy()
    dates = price_series.index
    n = len(dates)
    
    # =====================
    # Calcular medias móviles para visualización
    # =====================
    def lwma(series: pd.Series, window: int) -> pd.Series:
        def _wma(x):
            m = len(x)
            if m == 0:
                return np.nan
            weights = np.arange(1, m + 1)
            return float(np.dot(x, weights) / weights.sum())
        return series.rolling(window, min_periods=1).apply(_wma, raw=True)

    ma_df = pd.DataFrame({'close': price_series})
    ma_df['ema_54'] = ma_df['close'].ewm(span=54, adjust=False).mean()
    ma_df['sma_400'] = ma_df['close'].rolling(window=400, min_periods=1).mean()
    ma_df['lwma_144'] = lwma(ma_df['close'], 144)
    ma_df['lmwa_14'] = lwma(ma_df['close'], 14)
    # SMA 7 necesaria para la regla del usuario
    ma_df['sma_7'] = ma_df['close'].rolling(window=7, min_periods=1).mean()

    # MACD (standard 12/26/9)
    ma_df['ema_12'] = ma_df['close'].ewm(span=12, adjust=False).mean()
    ma_df['ema_26'] = ma_df['close'].ewm(span=26, adjust=False).mean()
    ma_df['macd'] = ma_df['ema_12'] - ma_df['ema_26']
    ma_df['macd_signal'] = ma_df['macd'].ewm(span=9, adjust=False).mean()
    ma_df['macd_hist'] = ma_df['macd'] - ma_df['macd_signal']

    # Reglas del usuario:
    # - Tendencia alcista si precio > SMA400, bajista si precio < SMA400
    ma_df['trend'] = np.where(ma_df['close'] > ma_df['sma_400'], 'bull', 'bear')

    # - Señal: si SMA7 < LWMA144 -> SELL (-1), else BUY (1)
    ma_df['rule_signal'] = np.where(ma_df['sma_7'] < ma_df['lwma_144'], -1, 1)
    
    # Verificar fechas de 2025
    mask_2025 = (dates >= pd.to_datetime('2025-01-01')) & (dates <= pd.to_datetime('2025-12-31'))
    available_idxs = [i for i, d in enumerate(dates) if mask_2025[i]]
    
    if not available_idxs:
        st.error(f"""
        ⚠️ No hay fechas de 2025 en los datos.
        Rango disponible: {dates.min().date()} a {dates.max().date()}
        """)
        st.stop()
    
except Exception as e:
    st.error(f"""
    ❌ Error al cargar los datos: {str(e)}
    
    **Solución:** Modifica la función `load_data()` en el código para cargar tus datos reales.
    """)
    st.stop()

# ============================================================================
# SIDEBAR - CONFIGURACIÓN
# ============================================================================
st.sidebar.header("⚙️ Configuración")

# Fechas disponibles en 2025
available_dates = [dates[i] for i in available_idxs]
selected_date = st.sidebar.date_input(
    "📅 Fecha de inicio",
    value=available_dates[0].date(),
    min_value=available_dates[0].date(),
    max_value=available_dates[-1].date()
)

# Encontrar el índice correspondiente
selected_datetime = pd.Timestamp(selected_date)
start_idx = dates.get_loc(dates[dates >= selected_datetime][0])

# Parámetros de simulación
st.sidebar.markdown("---")
st.sidebar.subheader("🎲 Parámetros de Simulación")

seed = st.sidebar.number_input(
    "Semilla aleatoria",
    min_value=0,
    max_value=99999,
    value=42,
    step=1,
    help="Cambia este valor para obtener diferentes resultados"
)

n_positions = st.sidebar.slider(
    "Número de posiciones",
    min_value=10,
    max_value=100,
    value=30,
    step=5,
    help="Total de operaciones a simular"
)

min_hold_days = st.sidebar.number_input(
    "Días mínimos de hold",
    min_value=1,
    max_value=30,
    value=1,
    step=1
)

max_hold_days = st.sidebar.slider(
    "Días máximos de hold",
    min_value=5,
    max_value=120,
    value=60,
    step=5,
    help="Duración máxima de cada posición"
)

# ATR-based stop options
use_atr_stop = st.sidebar.checkbox(
    "Usar stop basado en ATR",
    value=True,
    help='Usa ATR(14) para calcular stops dinámicos en lugar de EMA54+buffer'
)

atr_multiplier = st.sidebar.slider(
    "ATR multiplier (stop size)",
    min_value=0.5,
    max_value=4.0,
    value=1.5,
    step=0.1,
    help='Multiplicador de ATR para definir la distancia del stop'
)

# MACD / SMA proximity tuning (to allow buys near SMA400)
macd_thr_factor = st.sidebar.slider(
    "MACD threshold factor",
    min_value=0.1,
    max_value=1.0,
    value=0.35,
    step=0.05,
    help='Factor multiplicador sobre la desviación estándar de MACD para definir cruces significativas'
)

sma_proximity = st.sidebar.slider(
    "SMA proximity (fraction)",
    min_value=0.0,
    max_value=0.05,
    value=0.02,
    step=0.005,
    help='Permite entradas cuando el precio está dentro de esta fracción de la SMA400 (ej. 0.02 = 2%)'
)

# Opción: mostrar medias móviles en la UI
show_mas = st.sidebar.checkbox(
    "Mostrar Medias Móviles (EMA54, LWMA144, SMA400, LMWA14)",
    value=True
)

# Mostrar timeline de entradas sobre el gráfico de exposición
show_entry_timeline = st.sidebar.checkbox(
    "Mostrar timeline de entradas en gráfico de exposición",
    value=True
)

st.sidebar.markdown("---")
run_simulation = st.sidebar.button(
    "▶️ Ejecutar Simulación",
    type="primary",
    use_container_width=True
)

# Online surrogate options
st.sidebar.markdown('---')
use_surrogate = st.sidebar.checkbox('Usar Surrogate Online (predict reward)', value=False, help='Activa el surrogate que predice reward(state,params) y actualiza online')
surrogate_pool_size = st.sidebar.slider('Tamaño del pool de parámetros (arms)', min_value=8, max_value=120, value=32, step=4)
surrogate_reward_horizon = st.sidebar.number_input('Horizonte de recompensa H (barras)', min_value=1, max_value=30, value=5, step=1)
surrogate_strategy = st.sidebar.selectbox('Estrategia selección', ['argmax', 'epsilon_greedy'], index=0)
surrogate_epsilon = st.sidebar.slider('Epsilon (si epsilon_greedy)', 0.0, 0.5, 0.05, 0.01)

# Toggle to enable/disable online training of the surrogate (useful for experiments)
surrogate_trainable = st.sidebar.checkbox(
    'Enable surrogate training (online updates)',
    value=True,
    help='When disabled, surrogate.update() becomes a no-op — useful for controlled comparisons'
)

# Ejecutar agente de reglas (Langraph-style)
agent_backend = st.sidebar.selectbox("Agente:", ["local", "langraph"], index=1, help='Selecciona backend del agente')

run_rules_agent = st.sidebar.checkbox(
    "▶️ Ejecutar Agente de Reglas (Langraph)",
    value=False,
    help='Activa para ejecutar el agente y superponer sus señales en los gráficos'
)

# Mostrar/ocultar marcadores del agente independientemente de ejecutar el agente
show_agent_markers = st.sidebar.checkbox(
    "Mostrar Entradas del Agente",
    value=True,
    help='Si está activo, los marcadores de entrada generados por el agente se mostrarán en el gráfico de exposición'
)

# ============================================================================
# FUNCIÓN DE SIMULACIÓN
# ============================================================================
def simulate_trades(start_idx, seed, n_pos, min_hold, max_hold):
    """Genera trades aleatorios y calcula métricas"""
    np.random.seed(seed)
    
    trades = []
    for i in range(n_pos):
        # Entrada aleatoria
        entry_idx = np.random.randint(start_idx, max(start_idx + 1, n - max_hold))
        hold_days = np.random.randint(min_hold, max_hold + 1)
        exit_idx = min(entry_idx + hold_days, n - 1)
        
        entry_date = dates[entry_idx]
        exit_date = dates[exit_idx]
        entry_price = float(price_series.iloc[entry_idx])
        exit_price = float(price_series.iloc[exit_idx])
        
        direction = np.random.choice([1, -1])
        pnl = direction * (exit_price - entry_price)
        
        trades.append({
            'entry_date': entry_date,
            'exit_date': exit_date,
            'entry_price': entry_price,
            'exit_price': exit_price,
            'direction': 'LONG' if direction == 1 else 'SHORT',
            'direction_num': int(direction),
            'pnl': float(pnl),
            'return_pct': (pnl / entry_price) * 100 * direction,
            'hold_days': (exit_date - entry_date).days
        })
    
    trades_df = pd.DataFrame(trades).sort_values('entry_date').reset_index(drop=True)
    
    # P&L acumulado
    pnl_by_date = pd.Series(0.0, index=dates)
    for _, trade in trades_df.iterrows():
        pnl_by_date.loc[trade['exit_date']] += trade['pnl']
    realized_cum = pnl_by_date.cumsum()
    
    # Exposición
    open_counts = pd.Series(0, index=dates)
    for _, trade in trades_df.iterrows():
        open_counts.loc[trade['entry_date']:trade['exit_date']] += 1
    
    return trades_df, realized_cum, open_counts

# ============================================================================
# CÁLCULO DE MÉTRICAS
# ============================================================================
def calculate_metrics(trades_df):
    """Calcula métricas de performance"""
    total_pnl = trades_df['pnl'].sum()
    avg_pnl = trades_df['pnl'].mean()
    
    winners = trades_df['pnl'] > 0
    losers = trades_df['pnl'] < 0
    win_rate = winners.mean() if len(trades_df) > 0 else 0
    
    avg_winner = trades_df.loc[winners, 'pnl'].mean() if winners.sum() > 0 else 0
    avg_loser = trades_df.loc[losers, 'pnl'].mean() if losers.sum() > 0 else 0
    
    profit_factor = (abs(avg_winner * winners.sum()) / abs(avg_loser * losers.sum()) 
                     if losers.sum() > 0 and avg_loser != 0 else None)
    
    return {
        'total_pnl': total_pnl,
        'avg_pnl': avg_pnl,
        'win_rate': win_rate,
        'num_winners': winners.sum(),
        'num_losers': losers.sum(),
        'avg_winner': avg_winner,
        'avg_loser': avg_loser,
        'profit_factor': profit_factor
    }

# ============================================================================
# EJECUCIÓN Y VISUALIZACIÓN
# ============================================================================
if run_simulation:
    with st.spinner('🔄 Ejecutando simulación...'):
        # Ejecutar simulación
        trades_df, realized_cum, open_counts = simulate_trades(
            start_idx, seed, n_positions, min_hold_days, max_hold_days
        )
        
        # Calcular métricas
        metrics = calculate_metrics(trades_df)

        # Ejecutar agente de reglas (si el usuario lo solicitó) ANTES de dibujar los gráficos
        rules_df = None
        rules_metrics = None
        pnl_cum_agent = None
        surrogate_experiences = []
        if run_rules_agent:
            with st.spinner('📡 Ejecutando agente de reglas...'):
                try:
                    # Prepare surrogate if requested
                    surrogate_obj = None
                    params_pool = None
                    if use_surrogate:
                        if not SURROGATE_AVAILABLE:
                            st.warning('El módulo `online_surrogate` no está disponible. Instálalo o revisa el archivo.')
                            use_surrogate = False
                        else:
                            # Build a discrete pool of parameter dicts
                            # Parameter names we will control
                            param_names = ['min_hold','max_hold','stop_buffer_pct','atr_multiplier','risk_reward_ratio','macd_thr_factor','sma_proximity']
                            # Simple grid sampling across ranges
                            # Build a structured parameter grid and sample up to pool size
                            import itertools
                            rng = np.random.RandomState(seed)
                            min_hold_vals = list(range(1, 6))
                            max_hold_vals = list(range(6, max(12, int(max_hold_days)) + 1, max(1, int((max_hold_days)//6))))
                            stop_buffer_vals = list(np.linspace(0.0, 0.02, 5))
                            atr_mult_vals = list(np.linspace(0.5, 3.0, 5))
                            rr_vals = list(np.linspace(1.0, 3.0, 5))
                            macd_vals = list(np.linspace(0.1, 0.8, 6))
                            sma_vals = list(np.linspace(0.0, 0.05, 6))

                            full_grid = []
                            for (mh, Mh, sb, am, rr, mc, sm) in itertools.product(min_hold_vals, max_hold_vals, stop_buffer_vals, atr_mult_vals, rr_vals, macd_vals, sma_vals):
                                if Mh <= mh:
                                    continue
                                cfg = {
                                    'min_hold': int(mh),
                                    'max_hold': int(Mh),
                                    'stop_buffer_pct': float(sb),
                                    'atr_multiplier': float(am),
                                    'risk_reward_ratio': float(rr),
                                    'macd_thr_factor': float(mc),
                                    'sma_proximity': float(sm)
                                }
                                full_grid.append(cfg)

                            # If grid larger than desired pool, sample deterministically with rng
                            if len(full_grid) > surrogate_pool_size:
                                idxs = rng.choice(len(full_grid), size=surrogate_pool_size, replace=False)
                                params_pool = [full_grid[i] for i in idxs]
                            else:
                                params_pool = full_grid
                            # instantiate surrogate with detected state dim
                            # state_dim derived from features we compute below (6 features)
                            state_dim = 6
                            try:
                                surrogate_obj = OnlineSurrogate(param_names=param_names, state_dim=state_dim, trainable=surrogate_trainable)
                            except Exception as e:
                                st.warning(f'No se pudo crear OnlineSurrogate: {e}')
                                surrogate_obj = None

                    if agent_backend == 'langraph':
                        ag = langraph_agent.create_agent(config=None)
                        # Pass simulator parameters so agent analyzes the same window
                        rules_df, pnl_cum_agent, rules_metrics = ag.run(
                            price_series,
                            start_idx=start_idx,
                            end_idx=None,
                            seed=seed,
                            n_positions=n_positions,
                            min_hold=min_hold_days,
                            max_hold=max_hold_days
                        )
                    else:
                        # If surrogate is active, use it to select a config for this run
                        chosen_cfg = None
                        chosen_idx = None
                        if surrogate_obj is not None and params_pool is not None:
                            # compute a lightweight state vector from indicators at start_idx
                            def compute_state_from_index(idx):
                                # features: macd_hist, ema54_slope (pct), lwma144_slope, dist_lwma144, atr_14, price_mom_3
                                srow = ma_df.iloc[idx]
                                macd_hist = float(srow.get('macd_hist', 0.0))
                                ema54_slope = float((srow.get('ema_54', 0.0) - ma_df['ema_54'].shift(3).iloc[idx]) / (ma_df['ema_54'].shift(3).iloc[idx] if ma_df['ema_54'].shift(3).iloc[idx] != 0 else 1)) if 'ema_54' in ma_df.columns else 0.0
                                lwma144_slope = float((srow.get('lwma_144', 0.0) - ma_df['lwma_144'].shift(5).iloc[idx]) / (ma_df['lwma_144'].shift(5).iloc[idx] if ma_df['lwma_144'].shift(5).iloc[idx] != 0 else 1)) if 'lwma_144' in ma_df.columns else 0.0
                                dist_lwma144 = float((srow.get('close', 0.0) - srow.get('lwma_144', 1.0)) / (srow.get('lwma_144', 1.0))) if 'lwma_144' in ma_df.columns else 0.0
                                atr_14 = float(ma_df['close'].diff().abs().rolling(14, min_periods=1).mean().iloc[idx])
                                price_mom_3 = float(ma_df['close'].pct_change(3).fillna(0).iloc[idx])
                                return np.asarray([macd_hist, ema54_slope, lwma144_slope, dist_lwma144, atr_14, price_mom_3], dtype=np.float32)

                            state_vec = compute_state_from_index(start_idx)
                            try:
                                chosen_idx = surrogate_obj.select(state_vec, params_pool, strategy=surrogate_strategy, epsilon=surrogate_epsilon)
                                chosen_cfg = params_pool[int(chosen_idx)]
                                st.info(f'Surrogate selected config #{chosen_idx}: {chosen_cfg}')
                            except Exception as e:
                                st.warning(f'Error selecting from surrogate: {e}')

                        # If surrogate not active or selection failed, fallback to TF/quick-grid as before
                        if chosen_cfg is None:
                            try:
                                cfg, _ = optimize_params_tf.infer_best_params(price_series)
                                min_hold_days = cfg['min_hold']
                                max_hold_days = cfg['max_hold']
                                stop_buffer_pct = cfg['stop_buffer_pct']
                                st.info(f"Using optimized params (TF): min_hold={min_hold_days}, max_hold={max_hold_days}, stop_buffer_pct={stop_buffer_pct}")
                            except Exception as e:
                                # TensorFlow inference failed or TF not installed — fall back to a fast local grid evaluator
                                st.warning(f"TF inference unavailable: {e}. Running quick local grid search as fallback.")
                                try:
                                    import quick_opt_grid
                                    best_cfg, results = quick_opt_grid.find_best(price_series)
                                    if best_cfg is not None:
                                        min_hold_days = best_cfg['min_hold']
                                        max_hold_days = best_cfg['max_hold']
                                        stop_buffer_pct = best_cfg['stop_buffer_pct']
                                        st.info(f"Using quick-grid params: min_hold={min_hold_days}, max_hold={max_hold_days}, stop_buffer_pct={stop_buffer_pct}")
                                    else:
                                        st.warning('Quick grid returned no configuration; using default stop_buffer_pct=0.005')
                                        stop_buffer_pct = 0.005
                                except Exception as e2:
                                    st.warning(f"Quick grid fallback failed: {e2}. Using default params.")
                                    stop_buffer_pct = 0.005
                        else:
                            # Apply chosen_cfg values to simulation params
                            min_hold_days = int(chosen_cfg.get('min_hold', min_hold_days))
                            max_hold_days = int(chosen_cfg.get('max_hold', max_hold_days))
                            stop_buffer_pct = float(chosen_cfg.get('stop_buffer_pct', 0.005))

                        rules_df, pnl_cum_agent, rules_metrics = rule_agent.run_agent(
                            price_series,
                            start_idx=start_idx,
                            end_idx=None,
                            seed=seed,
                            n_positions=n_positions,
                            min_hold=min_hold_days,
                            max_hold=max_hold_days,
                            stop_buffer_pct=stop_buffer_pct,
                            use_atr_stop=use_atr_stop,
                            atr_multiplier=atr_multiplier,
                            macd_thr_factor=macd_thr_factor,
                            sma_proximity=sma_proximity
                        )
                        # If surrogate was active and we have a chosen_cfg, compute reward and update surrogate
                        if surrogate_obj is not None and chosen_cfg is not None:
                            try:
                                # Reward: use rules_metrics.total_pnl if present, else sum of generated trades
                                reward = None
                                if isinstance(rules_metrics, dict) and 'total_pnl' in rules_metrics:
                                    reward = float(rules_metrics['total_pnl'])
                                elif isinstance(rules_metrics, dict) and 'trades_df' in rules_metrics:
                                    reward = float(rules_metrics['trades_df']['pnl'].sum())
                                else:
                                    reward = float(0.0)

                                # compute same state_vec used for selection
                                try:
                                    state_vec = compute_state_from_index(start_idx)
                                    pvec = params_to_vector(chosen_cfg, surrogate_obj.param_names)
                                    trained = False
                                    try:
                                        trained = bool(surrogate_obj.update(state_vec, pvec, reward, epochs=1))
                                    except Exception:
                                        # keep UI flow robust even if update raises
                                        trained = False
                                    surrogate_experiences.append({**chosen_cfg, 'reward': reward, 'start_idx': int(start_idx), 'trained': bool(trained)})
                                except Exception as e:
                                    st.warning(f'Error updating surrogate: {e}')
                            except Exception:
                                pass
                except Exception as e:
                    # Report agent error to the UI so the user sees why it failed
                    st.error(f"❌ Error al ejecutar el agente: {str(e)}")
                    # fallback: continue without agent overlays
                    rules_df = None
                    rules_metrics = None
                    pnl_cum_agent = None

                # If we obtained a DataFrame, try to normalize it so plotting works
                try:
                    if isinstance(rules_df, pd.DataFrame):
                        # Ensure datetime index
                        try:
                            if not pd.api.types.is_datetime64_any_dtype(rules_df.index):
                                # If there's a date-like column, prefer that
                                if 'date' in rules_df.columns:
                                    rules_df = rules_df.set_index(pd.to_datetime(rules_df['date']))
                                elif 'timestamp' in rules_df.columns:
                                    rules_df = rules_df.set_index(pd.to_datetime(rules_df['timestamp']))
                                else:
                                    rules_df.index = pd.to_datetime(rules_df.index)
                        except Exception as _e:
                            st.warning(f"No se pudo convertir el índice de señales a datetime: {_e}")

                        # Ensure there's a 'position' column (1 long, -1 short). Try to derive it.
                        if 'position' not in rules_df.columns:
                            # Prefer reconstructing a persistent 'position' series from explicit entry/exit signals
                            if 'entry_signal' in rules_df.columns or 'exit_signal' in rules_df.columns:
                                try:
                                    pos_list = []
                                    cur_pos = 0
                                    # iterate in index order
                                    for _idx, row in rules_df.iterrows():
                                        entry = int(row.get('entry_signal', 0) or 0)
                                        exit_sig = int(row.get('exit_signal', 0) or 0)
                                        # process exit first
                                        if exit_sig == 1 and cur_pos == 1:
                                            cur_pos = 0
                                        elif exit_sig == -1 and cur_pos == -1:
                                            cur_pos = 0
                                        # then process entry
                                        if entry == 1:
                                            cur_pos = 1
                                        elif entry == -1:
                                            cur_pos = -1
                                        pos_list.append(cur_pos)
                                    rules_df['position'] = pd.Series(pos_list, index=rules_df.index)
                                except Exception:
                                    rules_df['position'] = 0
                                    st.warning("No se pudo derivar 'position' desde entry/exit signals; se usarán ceros.")
                                else:
                                    # Do NOT use 'rule_signal' as persistent position (would create markers everywhere)
                                    rules_df['position'] = 0
                                    st.warning("Las señales del agente no contienen 'entry_signal'/'exit_signal'; no se derivarán posiciones persistentes para evitar duplicados.")
                        # If the agent produced a synthesized trades_df, derive a position series from it as well
                        try:
                            if isinstance(rules_metrics, dict) and 'trades_df' in rules_metrics:
                                agent_trades_df = rules_metrics['trades_df']
                                # ensure datetime
                                try:
                                    agent_trades_df['entry_date'] = pd.to_datetime(agent_trades_df['entry_date'])
                                    agent_trades_df['exit_date'] = pd.to_datetime(agent_trades_df['exit_date'])
                                except Exception:
                                    pass
                                # build agent position series aligned to full dates index
                                agent_pos = pd.Series(0, index=dates)
                                for _, at in agent_trades_df.iterrows():
                                    try:
                                        s = pd.to_datetime(at['entry_date'])
                                        e = pd.to_datetime(at['exit_date'])
                                        mask = (agent_pos.index >= s) & (agent_pos.index <= e)
                                        agent_pos.loc[mask] += 1
                                    except Exception:
                                        continue
                                # add a 'agent_position_count' column to metrics for UI
                                rules_metrics.setdefault('diagnostics', {})
                                rules_metrics['diagnostics']['agent_max_open'] = int(agent_pos.max())
                                # attach agent_pos for plotting later
                                rules_metrics['agent_open_counts'] = agent_pos
                        except Exception:
                            pass
                except Exception:
                    # Non-blocking: keep going even if normalization fails
                    pass
        
        # ====================================================================
        # MÉTRICAS PRINCIPALES
        # ====================================================================
        st.markdown("---")
        st.header("📊 Resultados de la Simulación")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Total P&L",
                f"${metrics['total_pnl']:,.2f}",
                delta=f"{metrics['total_pnl']:+.2f}"
            )
        
        with col2:
            st.metric(
                "P&L Promedio",
                f"${metrics['avg_pnl']:,.2f}"
            )
        
        with col3:
            st.metric(
                "Win Rate",
                f"{metrics['win_rate']:.1%}",
                delta=f"{metrics['num_winners']}/{len(trades_df)}"
            )
        
        with col4:
            if metrics['profit_factor'] is not None:
                st.metric(
                    "Profit Factor",
                    f"{metrics['profit_factor']:.2f}"
                )
            else:
                st.metric("Profit Factor", "N/A")
        
        # Métricas adicionales
        col5, col6, col7, col8 = st.columns(4)
        
        with col5:
            st.metric("P&L Ganador Prom.", f"${metrics['avg_winner']:,.2f}")
        
        with col6:
            st.metric("P&L Perdedor Prom.", f"${metrics['avg_loser']:,.2f}")
        
        with col7:
            max_open = open_counts.max()
            st.metric("Max Posiciones Abiertas", f"{max_open:.0f}")
        
        with col8:
            avg_hold = trades_df['hold_days'].mean()
            st.metric("Hold Promedio", f"{avg_hold:.1f} días")
        
        # ====================================================================
        # GRÁFICOS
        # ====================================================================
        st.markdown("---")
        st.header("📈 Visualización")
        
        # Crear figura con 3 subplots (Precio, P&L, Exposición)
        fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
        
        # Panel 1: Precio y trades
        axes[0].plot(dates, price_series, label='Precio de cierre', 
                    color='#2E86AB', linewidth=1.5, alpha=0.8)

        # Las señales de trading definidas por reglas (SMA7 vs LWMA144 y tendencia SMA400)
        # se documentan en el archivo `stock_analitics/rules.md` y no se muestran en el gráfico.

        # Dibujar medias móviles si el usuario lo solicita
        if 'show_mas' in globals() or 'show_mas' in locals():
            try:
                if show_mas:
                    # Medias móviles: EMA54 = fucsia, LWMA144 = amarilla, SMA400 = negra más gruesa
                    axes[0].plot(dates, ma_df['ema_54'], label='EMA 54', color='#FF00FF', linewidth=1)
                    axes[0].plot(dates, ma_df['lwma_144'], label='LWMA 144', color='#FFD700', linewidth=1)
                    axes[0].plot(dates, ma_df['sma_400'], label='SMA 400', color='#000000', linewidth=2.5)
                    axes[0].plot(dates, ma_df['lmwa_14'], label='LMWA 14', color='#003366', linewidth=1)
            except Exception:
                # En caso de algún problema con las columnas, seguir sin bloquear la UI
                pass
        
        long_trades = trades_df[trades_df['direction'] == 'LONG']
        short_trades = trades_df[trades_df['direction'] == 'SHORT']
        
        axes[0].scatter(long_trades['entry_date'], long_trades['entry_price'], 
                       marker='^', s=100, color='#06D6A0', label='Entry LONG', 
                       zorder=5, edgecolors='black', linewidths=0.5)
        axes[0].scatter(short_trades['entry_date'], short_trades['entry_price'], 
                       marker='v', s=100, color='#EF476F', label='Entry SHORT', 
                       zorder=5, edgecolors='black', linewidths=0.5)
        # Agent markers are NOT plotted on the global price chart by design.
        # Agent entries will be shown only in the Agent-specific chart below.
        # Exit markers removed per user request
        
        axes[0].set_ylabel('Precio ($)', fontsize=11, fontweight='bold')
        axes[0].legend(loc='best', framealpha=0.9)
        axes[0].grid(True, alpha=0.3)
        axes[0].set_title('Evolución del Precio y Posiciones', fontsize=13, fontweight='bold')
        
        # Panel 2: P&L acumulado
        axes[1].plot(dates, realized_cum, label='P&L acumulado realizado', 
            color='#118AB2', linewidth=2)
        axes[1].fill_between(dates, 0, realized_cum, 
                where=(realized_cum >= 0), color='#06D6A0', alpha=0.3)
        axes[1].fill_between(dates, 0, realized_cum, 
                where=(realized_cum < 0), color='#EF476F', alpha=0.3)
        axes[1].axhline(0, color='gray', linestyle='--', linewidth=1, alpha=0.7)
        axes[1].set_ylabel('P&L Acumulado ($)', fontsize=11, fontweight='bold')
        axes[1].legend(loc='best', framealpha=0.9)
        axes[1].grid(True, alpha=0.3)
        axes[1].set_title('P&L Acumulado Realizado', fontsize=13, fontweight='bold')
        
        # Panel 3: Exposición
        axes[2].fill_between(dates, 0, open_counts, color='#F77F00', alpha=0.6)
        axes[2].plot(dates, open_counts, color='#D62828', linewidth=1.5, 
            label='Posiciones abiertas')
        # Superponer marcadores de fecha de entrada (simulación y opcionalmente agente)
        if 'show_entry_timeline' in globals() or 'show_entry_timeline' in locals():
            try:
                if show_entry_timeline and not trades_df.empty:
                    # altura para los markers: valor de exposición en esa fecha + un pequeño offset
                    entry_heights = open_counts.reindex(trades_df['entry_date']).fillna(0) + 0.15
                    colors = trades_df['direction'].map({'LONG': '#06D6A0', 'SHORT': '#EF476F'})
                    axes[2].scatter(trades_df['entry_date'], entry_heights,
                                    c=colors, s=60, marker='o', edgecolors='black', linewidths=0.4,
                                    label='Entradas (Simulación)', zorder=7)

                # Si el agente ha generado entradas, superponerlas también (cuando existan)
                # Agent entry markers are intentionally NOT plotted on the exposure subplot.
                # Exposure subplot shows only simulated trades' entries (above).
            except Exception:
                pass
        axes[2].set_ylabel('Nº Posiciones', fontsize=11, fontweight='bold')
        axes[2].set_xlabel('Fecha', fontsize=11, fontweight='bold')
        axes[2].legend(loc='best', framealpha=0.9)
        axes[2].grid(True, alpha=0.3)
        axes[2].set_title('Exposición (Posiciones Abiertas)', fontsize=13, fontweight='bold')
        
        plt.tight_layout()
        st.pyplot(fig)

        # (Standalone timeline plot removed — entries are shown on the exposure subplot)

        # If user enabled the rules agent, show its results (metrics, P&L curve, signals)
        if run_rules_agent:
            st.markdown("---")
            st.header("🤖 Resultados del Agente de Reglas (Langraph)")

            col_a, col_b = st.columns(2)
            with col_a:
                if rules_metrics:
                    st.metric('Total P&L (reglas)', f"${rules_metrics.get('total_pnl', 0.0):.2f}")
                    st.metric('Nº Trades', f"{rules_metrics.get('num_trades', 0)}")
                else:
                    st.write('No hay métricas del agente disponibles')
            with col_b:
                if rules_metrics:
                    st.metric('Win Rate', f"{rules_metrics.get('win_rate', 0.0):.1%}")
                    st.metric('Avg Trade PnL', f"${rules_metrics.get('avg_trade_pnl', 0.0):.2f}")
                else:
                    st.write('No hay métricas del agente disponibles')

            # Plot P&L acumulado del agente si está disponible
            try:
                if pnl_cum_agent is not None:
                    st.line_chart(pnl_cum_agent)
            except Exception:
                pass

            # Debug / diagnostics for agent signals
            st.subheader('🔎 Diagnóstico de Señales del Agente')
            try:
                if isinstance(rules_df, pd.DataFrame):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write('Distribución de rule_signal:')
                        try:
                            st.write(rules_df['rule_signal'].value_counts())
                        except Exception:
                            st.write('No disponible')
                        # crossover stats
                        if 'entry_signal' in rules_df.columns:
                            st.write('Número de crossovers (entry_signal != 0):', int((rules_df['entry_signal'] != 0).sum()))
                    with col2:
                        st.write('Primeras filas de rules_df:')
                        st.dataframe(rules_df.head(10))
                else:
                    st.write('No hay DataFrame de señales disponible')
            except Exception as _:
                st.write('No se pudo mostrar diagnósticos del agente')

                # Surrogate diagnostics (help debugging learning)
                try:
                    st.subheader('🧠 Surrogate diagnostics')
                    if 'surrogate_obj' in locals() and surrogate_obj is not None:
                        try:
                            st.write('Surrogate trainable:', bool(getattr(surrogate_obj, 'trainable', True)))
                            st.write('Surrogate replay enabled:', bool(getattr(surrogate_obj, 'replay', False)))
                            st.write('Surrogate replay buffer size:', int(getattr(surrogate_obj, 'replay_buffer_size', 0)))
                            # buffer length if available
                            buf_len = len(getattr(surrogate_obj, '_replay_buffer', [])) if hasattr(surrogate_obj, '_replay_buffer') else len(surrogate_experiences)
                            st.write('Surrogate buffer length (samples):', int(buf_len))
                        except Exception as e:
                            st.write('No se pudo leer atributos del surrogate:', e)

                        # show recent experiences collected during this UI run
                        try:
                            if len(surrogate_experiences) > 0:
                                st.write(f'Experiences collected this session: {len(surrogate_experiences)}')
                                df_se = pd.DataFrame(surrogate_experiences)
                                st.dataframe(df_se.tail(10))
                                csv_se = df_se.to_csv(index=False).encode('utf-8')
                                st.download_button('📥 Descargar Surrogate Experiences (CSV)', data=csv_se, file_name='surrogate_experiences.csv', mime='text/csv')
                            else:
                                st.write('No experiences collected in this session yet.')
                        except Exception as e:
                            st.write('Error mostrando experiences:', e)
                    else:
                        st.write('Surrogate no está inicializado en esta ejecución')
                except Exception:
                    pass

            # If the agent generated trades via the synthesize path, show them
            try:
                if rules_metrics:
                    st.write('Keys in rules_metrics:', list(rules_metrics.keys()))
                if rules_metrics and 'trades_df' in rules_metrics:
                    st.subheader('📋 Trades Generados por el Agente')
                    trades_df_agent = rules_metrics['trades_df']
                    st.write(f'Numero de trades generados: {len(trades_df_agent)}')
                    st.dataframe(trades_df_agent[['entry_date','direction','entry_price','exit_date','pnl']].head(200))
                    csv_a = trades_df_agent.to_csv(index=False).encode('utf-8')
                    st.download_button('📥 Descargar Trades del Agente (CSV)', data=csv_a, file_name='trades_agent.csv', mime='text/csv')
            except Exception:
                pass

            # --- Gráfico específico del Agente (precio y posiciones detectadas) ---
            try:
                if isinstance(rules_df, pd.DataFrame) and not rules_df.empty:
                    # Determine plotting window from rules_df index
                    ag_start = rules_df.index.min()
                    ag_end = rules_df.index.max()

                    # Try to slice the original price series for the agent window
                    try:
                        price_agent = price_series.loc[ag_start:ag_end]
                    except Exception:
                        price_agent = price_series.reindex(rules_df.index).fillna(method='ffill')

                    # Build an interactive Plotly figure with price + indicators (top) and MACD (bottom)
                    try:
                        ma_slice = ma_df.reindex(price_agent.index)
                    except Exception:
                        ma_slice = pd.DataFrame(index=price_agent.index)

                    # Ensure MACD exists in ma_slice (compute if necessary)
                    if 'macd' not in ma_slice.columns or 'macd_signal' not in ma_slice.columns:
                        ma_slice['ema_12'] = price_agent.ewm(span=12, adjust=False).mean()
                        ma_slice['ema_26'] = price_agent.ewm(span=26, adjust=False).mean()
                        ma_slice['macd'] = ma_slice['ema_12'] - ma_slice['ema_26']
                        ma_slice['macd_signal'] = ma_slice['macd'].ewm(span=9, adjust=False).mean()
                        ma_slice['macd_hist'] = ma_slice['macd'] - ma_slice['macd_signal']

                    fig_ag = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.05)

                    # Price + moving averages (row 1)
                    fig_ag.add_trace(go.Scatter(x=price_agent.index, y=price_agent.values, mode='lines', name='Precio (Agente)', line=dict(color='#2E86AB', width=2)), row=1, col=1)
                    if not ma_slice.empty:
                        if 'ema_54' in ma_slice.columns:
                            fig_ag.add_trace(go.Scatter(x=ma_slice.index, y=ma_slice['ema_54'], mode='lines', name='EMA 54', line=dict(color='#FF00FF', width=1)), row=1, col=1)
                        if 'lwma_144' in ma_slice.columns:
                            fig_ag.add_trace(go.Scatter(x=ma_slice.index, y=ma_slice['lwma_144'], mode='lines', name='LWMA 144', line=dict(color='#FFD700', width=1)), row=1, col=1)
                        if 'sma_400' in ma_slice.columns:
                            fig_ag.add_trace(go.Scatter(x=ma_slice.index, y=ma_slice['sma_400'], mode='lines', name='SMA 400', line=dict(color='#000000', width=2)), row=1, col=1)

                    # Agent entry markers: use rules_df persistent 'position' or trades_df if available
                    try:
                        # Prefer synthesized trades_df if present
                        agent_entries_df = None
                        if isinstance(rules_metrics, dict) and 'trades_df' in rules_metrics:
                            agent_entries_df = rules_metrics['trades_df']
                        else:
                            # fallback to rules_df derived positions
                            if 'position' in rules_df.columns:
                                pos = rules_df['position'].reindex(price_agent.index).fillna(0)
                                entry_mask = (pos != 0) & (pos.shift(1).fillna(0) == 0)
                                agent_entries_df = rules_df.loc[entry_mask].copy()

                        if agent_entries_df is not None and not agent_entries_df.empty:
                            # normalize dates
                            try:
                                agent_entries_df['entry_date'] = pd.to_datetime(agent_entries_df.get('entry_date', agent_entries_df.index))
                            except Exception:
                                agent_entries_df['entry_date'] = agent_entries_df.index
                            longs = agent_entries_df[agent_entries_df.get('direction', agent_entries_df.get('position', 0)) ==  'LONG'] if 'direction' in agent_entries_df.columns else agent_entries_df[agent_entries_df.get('direction_num', agent_entries_df.get('position', 0)) == 1]
                            shorts = agent_entries_df[agent_entries_df.get('direction', agent_entries_df.get('position', 0)) == 'SHORT'] if 'direction' in agent_entries_df.columns else agent_entries_df[agent_entries_df.get('direction_num', agent_entries_df.get('position', 0)) == -1]
                            # LONG markers
                            if len(longs) > 0:
                                y_long = longs.get('entry_price') if 'entry_price' in longs.columns else price_agent.reindex(longs['entry_date']).values
                                fig_ag.add_trace(go.Scatter(x=longs['entry_date'], y=y_long, mode='markers', name='Entry LONG (Agente)', marker=dict(symbol='triangle-up', color='#0b9bff', size=10, line=dict(color='black', width=1))), row=1, col=1)
                            # SHORT markers
                            if len(shorts) > 0:
                                y_short = shorts.get('entry_price') if 'entry_price' in shorts.columns else price_agent.reindex(shorts['entry_date']).values
                                fig_ag.add_trace(go.Scatter(x=shorts['entry_date'], y=y_short, mode='markers', name='Entry SHORT (Agente)', marker=dict(symbol='triangle-down', color='#ff6b6b', size=10, line=dict(color='black', width=1))), row=1, col=1)
                            # --- EXIT markers (when agent cancels/closes positions) ---
                            try:
                                # If trades_df exists, prefer its exit_date/exit_price
                                if isinstance(rules_metrics, dict) and 'trades_df' in rules_metrics:
                                    exits_df = rules_metrics['trades_df']
                                    if not exits_df.empty and 'exit_date' in exits_df.columns:
                                        try:
                                            exits_df['exit_date'] = pd.to_datetime(exits_df['exit_date'])
                                        except Exception:
                                            pass
                                        y_exit = exits_df['exit_price'] if 'exit_price' in exits_df.columns else price_agent.reindex(exits_df['exit_date']).values
                                        # color by exit reason if available
                                        if 'exit_reason' in exits_df.columns:
                                            colors = ['#06D6A0' if r == 'take_profit' else ('#EF476F' if r == 'stop_loss' else '#666666') for r in exits_df['exit_reason']]
                                        else:
                                            colors = ['#666666'] * len(exits_df)

                                        # Prepare hover text (date, reason, pnl if available)
                                        hover_texts = []
                                        for i, row in exits_df.iterrows():
                                            d = row.get('exit_date', '')
                                            reason = row.get('exit_reason', '') if 'exit_reason' in row.index else ''
                                            pnl = row.get('pnl', None) if 'pnl' in row.index else None
                                            parts = []
                                            try:
                                                parts.append(f"Exit: {pd.to_datetime(d).strftime('%Y-%m-%d')}")
                                            except Exception:
                                                parts.append(f"Exit: {d}")
                                            if reason:
                                                parts.append(f"Reason: {reason}")
                                            if pnl is not None:
                                                parts.append(f"PnL: ${float(pnl):.2f}")
                                            hover_texts.append('<br>'.join(parts))

                                        fig_ag.add_trace(
                                            go.Scatter(
                                                x=exits_df['exit_date'],
                                                y=y_exit,
                                                mode='markers',
                                                name='Exit (Agente)',
                                                text=hover_texts,
                                                hovertemplate='%{text}<extra></extra>',
                                                marker=dict(symbol='x-open', color=colors, size=9, opacity=0.75, line=dict(color='black', width=0.5)),
                                                showlegend=True
                                            ),
                                            row=1,
                                            col=1
                                        )
                                else:
                                    # Fallback: derive exits from rules_df exit_signal if present
                                    if 'exit_signal' in rules_df.columns:
                                        exit_mask = (rules_df['exit_signal'] != 0)
                                        if exit_mask.any():
                                            exit_dates = rules_df.loc[exit_mask].index
                                            y_exit = price_agent.reindex(exit_dates).values
                                            hover_texts = [f"Exit: {d.strftime('%Y-%m-%d')}" for d in exit_dates]
                                            fig_ag.add_trace(
                                                go.Scatter(
                                                    x=exit_dates,
                                                    y=y_exit,
                                                    mode='markers',
                                                    name='Exit (Agente)',
                                                    text=hover_texts,
                                                    hovertemplate='%{text}<extra></extra>',
                                                    marker=dict(symbol='x-open', color='#666666', size=8, opacity=0.7, line=dict(color='black', width=0.4)),
                                                    showlegend=True
                                                ),
                                                row=1,
                                                col=1
                                            )
                            except Exception:
                                pass
                    except Exception:
                        pass

                    # MACD subplot (row 2)
                    fig_ag.add_trace(go.Scatter(x=ma_slice.index, y=ma_slice['macd'], name='MACD', line=dict(color='#444444', width=1)), row=2, col=1)
                    fig_ag.add_trace(go.Scatter(x=ma_slice.index, y=ma_slice['macd_signal'], name='MACD Signal', line=dict(color='#FF00FF', width=1)), row=2, col=1)
                    # histogram
                    fig_ag.add_trace(go.Bar(x=ma_slice.index, y=ma_slice['macd_hist'], name='MACD Hist', marker=dict(color=['#06D6A0' if v>=0 else '#EF476F' for v in ma_slice['macd_hist']])), row=2, col=1)

                    # Disable horizontal zoom/pan so zoom operates on price (y-axis) only
                    fig_ag.update_layout(height=600, showlegend=True, title_text='Precio y MACD del Agente (interactivo)', dragmode='zoom')
                    # Prevent horizontal zoom/pan by fixing the x-axis range; allow vertical zoom on y-axis
                    fig_ag.update_xaxes(fixedrange=True)
                    fig_ag.update_yaxes(fixedrange=False)
                    # Enable scroll/pad zooming (pinch/scroll) via Plotly config
                    plotly_config = {
                        'scrollZoom': True,
                        'displayModeBar': True,
                        'modeBarButtonsToAdd': ['zoom2d', 'pan2d']
                    }
                    st.plotly_chart(fig_ag, use_container_width=True, config=plotly_config)
                    
            except Exception:
                pass

            # Mostrar sample de señales
            st.subheader('Señales (muestra)')
            try:
                if isinstance(rules_df, pd.DataFrame):
                    st.dataframe(rules_df[['close','sma_7','lwma_144','sma_400','trend','rule_signal']].tail(200))
                else:
                    st.write('No hay señales disponibles')
            except Exception:
                try:
                    st.dataframe(rules_df.tail(200))
                except Exception:
                    st.write('No hay señales disponibles')

            # Exportar señales a CSV y ofrecer descarga
            try:
                if isinstance(rules_df, pd.DataFrame):
                    csv = rules_df.reset_index().to_csv(index=False).encode('utf-8')
                    st.download_button('📥 Descargar Señales (CSV)', data=csv, file_name='signals_rules.csv', mime='text/csv')
            except Exception:
                pass
        
        # ====================================================================
        # TABLA DE TRADES
        # ====================================================================
        st.markdown("---")
        st.header("📋 Detalle de Operaciones")
        
        # Tabs para mejor organización
        tab1, tab2 = st.tabs(["🔝 Mejores Trades", "📊 Todas las Operaciones"])
        
        with tab1:
            st.subheader("Top 10 Mejores Trades")
            top_trades = trades_df.nlargest(10, 'pnl')[
                ['entry_date', 'exit_date', 'direction', 'entry_price', 
                 'exit_price', 'pnl', 'return_pct', 'hold_days']
            ]
            st.dataframe(
                top_trades.style.format({
                    'entry_price': '${:.2f}',
                    'exit_price': '${:.2f}',
                    'pnl': '${:.2f}',
                    'return_pct': '{:.2f}%'
                }),
                use_container_width=True
            )
            
            st.subheader("Top 10 Peores Trades")
            worst_trades = trades_df.nsmallest(10, 'pnl')[
                ['entry_date', 'exit_date', 'direction', 'entry_price', 
                 'exit_price', 'pnl', 'return_pct', 'hold_days']
            ]
            st.dataframe(
                worst_trades.style.format({
                    'entry_price': '${:.2f}',
                    'exit_price': '${:.2f}',
                    'pnl': '${:.2f}',
                    'return_pct': '{:.2f}%'
                }),
                use_container_width=True
            )
        
        with tab2:
            st.dataframe(
                trades_df[['entry_date', 'exit_date', 'direction', 'entry_price', 
                          'exit_price', 'pnl', 'return_pct', 'hold_days']].style.format({
                    'entry_price': '${:.2f}',
                    'exit_price': '${:.2f}',
                    'pnl': '${:.2f}',
                    'return_pct': '{:.2f}%'
                }),
                use_container_width=True,
                height=400
            )
        
        # ====================================================================
        # DESCARGA DE DATOS
        # ====================================================================
        st.markdown("---")
        st.header("💾 Exportar Datos")
        
        col_download1, col_download2 = st.columns(2)
        
        with col_download1:
            csv = trades_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Descargar Trades (CSV)",
                data=csv,
                file_name=f"trades_simulacion_{selected_date}_{seed}.csv",
                mime="text/csv",
                use_container_width=True
            )
        
        with col_download2:
            # Resumen en CSV
            summary_data = pd.DataFrame([metrics])
            summary_csv = summary_data.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Descargar Resumen (CSV)",
                data=summary_csv,
                file_name=f"resumen_simulacion_{selected_date}_{seed}.csv",
                mime="text/csv",
                use_container_width=True
            )

else:
    # Mensaje inicial
    st.info("👈 Configura los parámetros en el panel lateral y presiona **'Ejecutar Simulación'**")
    
    # Mostrar preview de los datos
    st.subheader("📊 Vista Previa de los Datos")
    st.line_chart(price_series)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Primer Precio", f"${price_series.iloc[0]:.2f}")
    with col2:
        st.metric("Último Precio", f"${price_series.iloc[-1]:.2f}")
    with col3:
        st.metric("Total Días", f"{len(price_series)}")

# ============================================================================
# FOOTER
# ============================================================================
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 20px;'>
    📈 Simulador de Trading | Desarrollado con Streamlit
</div>
""", unsafe_allow_html=True)