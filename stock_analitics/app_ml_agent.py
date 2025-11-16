import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import langraph_agent

# Configuración de página
st.set_page_config(page_title='Trading Agent ML', page_icon='📈', layout='wide')

st.title('🤖 Agente de Trading con Optimización ML')

# Sidebar con configuración
st.sidebar.header('⚙️ Configuración')

# Parámetros del agente
n_positions = st.sidebar.slider('Número de posiciones', 10, 50, 30)
seed = st.sidebar.slider('Semilla aleatoria', 0, 1000, 42)

# Opciones de optimización ML
use_ml = st.sidebar.checkbox('Usar Optimización ML', value=True)

# Generar datos de ejemplo
@st.cache_data
def generate_sample_data(days=731):
    dates = pd.date_range(start='2020-01-01', periods=days, freq='D')
    # Generar precios con tendencia y volatilidad
    np.random.seed(42)
    trend = np.linspace(100, 120, days)
    noise = np.random.normal(0, 2, days)
    prices = trend + noise
    return pd.Series(prices, index=dates)

price_series = generate_sample_data()

# Ejecutar agente
if st.button('🚀 Ejecutar Trading Agent', type='primary'):
    with st.spinner('Ejecutando agente de trading...'):
        try:
            # Crear agente
            config = {'use_ml_optimization': use_ml}
            agent = langraph_agent.create_agent(config)

            # Ejecutar
            df_signals, pnl_cum, metrics = agent.run(
                price_series,
                n_positions=n_positions,
                seed=seed
            )

            # Mostrar resultados
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric('P&L Total', f'${metrics["total_pnl"]:.2f}')
            with col2:
                st.metric('Win Rate', f'{metrics["win_rate"]*100:.1f}%')
            with col3:
                st.metric('Número de Trades', metrics['num_trades'])

            # Gráfico de P&L
            st.subheader('📊 Rendimiento Acumulado')
            st.line_chart(pnl_cum)

            # Tabla de trades
            if 'trades_df' in metrics:
                st.subheader('📋 Detalle de Trades')
                trades_df = metrics['trades_df']
                st.dataframe(trades_df[['entry_date', 'exit_date', 'direction', 'pnl', 'return_pct']].round(2))

        except Exception as e:
            st.error(f'Error ejecutando agente: {str(e)}')

# Información sobre mejoras
st.sidebar.markdown('---')
st.sidebar.subheader('🔧 Mejoras Recientes')
st.sidebar.markdown('''
✅ **Reglas optimizadas** con filtros de tendencia
✅ **Parámetros ML** adaptativos por mercado
✅ **Stop-loss dinámico** basado en EMA54
✅ **Mejor win rate** vs agente anterior
''')

st.sidebar.markdown('---')
st.sidebar.caption('Agente inteligente con TensorFlow')