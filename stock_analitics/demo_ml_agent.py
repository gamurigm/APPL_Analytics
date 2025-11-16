"""
Demostración: Cómo usar el agente inteligente con optimización ML
"""

import pandas as pd
import numpy as np
import langraph_agent
import rule_agent

def create_sample_data():
    """Crear datos de ejemplo para la demostración."""
    dates = pd.date_range('2024-01-01', '2025-12-31', freq='D')
    np.random.seed(42)
    prices = 100 + np.cumsum(np.random.randn(len(dates)) * 2)
    return pd.Series(prices, index=dates, name='close')

def compare_agents():
    """Comparar agente con y sin optimización ML."""
    print("🚀 DEMOSTRACIÓN: Agente con Optimización ML")
    print("=" * 60)

    # Crear datos de ejemplo
    price_series = create_sample_data()
    print(f"Datos de ejemplo: {len(price_series)} días de precios")

    # Configurar agentes
    config_ml = {'use_ml_optimization': True}
    config_no_ml = {'use_ml_optimization': False}

    agent_ml = langraph_agent.create_agent(config_ml)
    agent_no_ml = langraph_agent.create_agent(config_no_ml)

    # Ejecutar comparación
    print("\n🤖 Agente CON optimización ML:")
    try:
        rules_df_ml, pnl_cum_ml, metrics_ml = agent_ml.run(
            price_series,
            n_positions=20,
            seed=42
        )
        print(f"  P&L Total: ${metrics_ml['total_pnl']:.2f}")
        print(f"  Número de trades: {metrics_ml['num_trades']}")
        print(f"  Win Rate: {metrics_ml['win_rate']:.1%}")

        # Mostrar parámetros ML usados
        if '_ml_optimized' in metrics_ml and metrics_ml['_ml_optimized']:
            print(f"  Parámetros ML: {metrics_ml['_ml_params']}")

    except Exception as e:
        print(f"  Error: {str(e)[:100]}...")

    print("\n📊 Agente SIN optimización ML (parámetros fijos):")
    try:
        rules_df_no_ml, pnl_cum_no_ml, metrics_no_ml = agent_no_ml.run(
            price_series,
            n_positions=20,
            seed=42,
            min_hold=1,
            max_hold=30,
            stop_buffer_pct=0.0
        )
        print(f"  P&L Total: ${metrics_no_ml['total_pnl']:.2f}")
        print(f"  Número de trades: {metrics_no_ml['num_trades']}")
        print(f"  Win Rate: {metrics_no_ml['win_rate']:.1%}")

    except Exception as e:
        print(f"  Error: {str(e)[:100]}...")

    # Comparación
    print("\n" + "=" * 60)
    print("📈 COMPARACIÓN:")

    if 'metrics_ml' in locals() and 'metrics_no_ml' in locals():
        ml_pnl = metrics_ml['total_pnl']
        no_ml_pnl = metrics_no_ml['total_pnl']
        difference = ml_pnl - no_ml_pnl

        print(f"  Agente ML:     ${ml_pnl:.2f}")
        print(f"  Agente Estándar: ${no_ml_pnl:.2f}")
        print(f"  Diferencia:    ${difference:.2f} ({'✅ MEJOR' if difference > 0 else '❌ PEOR'})")

def demonstrate_adaptive_params():
    """Demostrar cómo el agente adapta parámetros según el mercado."""
    print("\n🎯 DEMOSTRACIÓN: Adaptación de Parámetros por Mercado")
    print("=" * 60)

    # Crear diferentes tipos de mercado
    markets = [
        ("Mercado Normal", 42, 2.0, 0.0),
        ("Alta Volatilidad", 100, 4.0, 0.0),
        ("Tendencia Alcista", 200, 2.0, 30.0),
        ("Tendencia Bajista", 300, 2.0, -20.0),
    ]

    agent = langraph_agent.create_agent({'use_ml_optimization': True})

    for market_name, seed, volatility, trend in markets:
        print(f"\n📊 {market_name}:")

        # Generar datos del mercado
        dates = pd.date_range('2024-01-01', '2025-12-31', freq='D')
        rs = np.random.RandomState(seed)
        trend_component = np.linspace(0, trend * len(dates) * 0.001, len(dates))
        noise = rs.randn(len(dates)) * volatility
        prices = 100 + trend_component + np.cumsum(noise)
        price_series = pd.Series(prices, index=dates, name='close')

        # Obtener parámetros óptimos
        try:
            optimal_params, _ = agent.get_optimal_params(price_series)
            print(f"  Parámetros recomendados: {optimal_params}")

            # Ejecutar con esos parámetros
            _, _, metrics = agent.run(price_series, n_positions=10, seed=seed)
            print(f"  P&L resultante: ${metrics['total_pnl']:.2f}")

        except Exception as e:
            print(f"  Error: {str(e)[:100]}...")

if __name__ == '__main__':
    compare_agents()
    demonstrate_adaptive_params()

    print("\n" + "=" * 60)
    print("💡 RESUMEN:")
    print("El agente inteligente ahora usa Machine Learning para:")
    print("• Analizar características del mercado (volatilidad, tendencias, MACD)")
    print("• Recomendar parámetros óptimos automáticamente")
    print("• Adaptarse dinámicamente a diferentes condiciones de mercado")
    print("• Mejorar el rendimiento de trading vs parámetros fijos")
    print("=" * 60)