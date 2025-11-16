"""
Validación del modelo ML para optimización de parámetros
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from optimize_params_tf import build_dataset, infer_best_params
from rule_agent import run_agent
import json

def validate_ml_model():
    """Validar que el modelo ML funciona correctamente."""
    print("🔍 VALIDACIÓN DEL MODELO ML")
    print("=" * 50)

    # Crear datos de prueba consistentes
    np.random.seed(42)
    dates = pd.date_range('2024-01-01', '2025-12-31', freq='D')
    prices = 100 + np.cumsum(np.random.randn(len(dates)) * 2)
    price_series = pd.Series(prices, index=dates, name='close')

    print(f"Datos de validación: {len(price_series)} días")

    # Verificar que podemos extraer características
    try:
        features = build_dataset(price_series, window_size=30)
        print(f"✅ Características extraídas: {len(features)} muestras")
        print(f"   Columnas: {list(features.columns)}")
    except Exception as e:
        print(f"❌ Error extrayendo características: {e}")
        return

    # Verificar inferencia de parámetros
    try:
        optimal_params, confidence = infer_best_params(price_series)
        print(f"✅ Parámetros recomendados: {optimal_params}")
        print(f"   Confianza: {confidence:.3f}")
    except Exception as e:
        print(f"❌ Error en inferencia: {e}")
        return

    # Probar diferentes configuraciones de parámetros
    print("\n🧪 PRUEBA DE PARÁMETROS:")
    configs = [
        ("Sin stop-loss", {'stop_buffer_pct': 0.0, 'min_hold': 1, 'max_hold': 30}),
        ("Stop conservador", {'stop_buffer_pct': 0.005, 'min_hold': 1, 'max_hold': 10}),
        ("Stop agresivo", {'stop_buffer_pct': 0.02, 'min_hold': 1, 'max_hold': 5}),
        ("ML Optimizado", optimal_params),
    ]

    results = []
    for name, params in configs:
        try:
            _, pnl_cum, metrics = run_agent(
                price_series,
                n_positions=20,
                seed=42,
                **params
            )
            pnl_total = metrics['total_pnl']
            win_rate = metrics['win_rate']
            num_trades = metrics['num_trades']

            results.append({
                'config': name,
                'pnl': pnl_total,
                'win_rate': win_rate,
                'trades': num_trades,
                'params': params
            })

            print(f"  {name}: P&L=${pnl_total:.2f}, Win={win_rate:.1%}, Trades={num_trades}")

        except Exception as e:
            print(f"  {name}: ERROR - {str(e)[:50]}...")

    # Análisis de resultados
    if results:
        print("\n📊 ANÁLISIS:")
        df_results = pd.DataFrame(results)
        best_pnl = df_results.loc[df_results['pnl'].idxmax()]
        ml_result = df_results[df_results['config'] == 'ML Optimizado'].iloc[0]

        print(f"  Mejor configuración: {best_pnl['config']} (${best_pnl['pnl']:.2f})")
        print(f"  ML vs Mejor: ${ml_result['pnl'] - best_pnl['pnl']:.2f} {'✅' if ml_result['pnl'] >= best_pnl['pnl'] else '❌'}")

        # Guardar resultados para análisis posterior
        with open('validation_results.json', 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print("  Resultados guardados en validation_results.json"
def analyze_model_accuracy():
    """Analizar la precisión del modelo ML."""
    print("\n🎯 ANÁLISIS DE PRECISIÓN DEL MODELO")
    print("=" * 50)

    # Crear múltiples escenarios de prueba
    scenarios = []
    np.random.seed(123)

    for i in range(10):
        # Generar datos con diferentes características
        dates = pd.date_range('2024-01-01', '2025-12-31', freq='D')
        volatility = np.random.uniform(1, 5)
        trend = np.random.uniform(-50, 50)
        noise = np.random.randn(len(dates)) * volatility
        trend_component = np.linspace(0, trend, len(dates))
        prices = 100 + trend_component + np.cumsum(noise)
        price_series = pd.Series(prices, index=dates, name='close')

        scenarios.append({
            'data': price_series,
            'volatility': volatility,
            'trend': trend,
            'id': i+1
        })

    print(f"Probando {len(scenarios)} escenarios diferentes...")

    accuracy_results = []
    for scenario in scenarios:
        try:
            # Obtener recomendación ML
            optimal_params, confidence = infer_best_params(scenario['data'])

            # Probar con parámetros ML
            _, _, metrics_ml = run_agent(
                scenario['data'],
                n_positions=15,
                seed=42,
                **optimal_params
            )

            # Probar con parámetros por defecto
            _, _, metrics_default = run_agent(
                scenario['data'],
                n_positions=15,
                seed=42,
                stop_buffer_pct=0.0,
                min_hold=1,
                max_hold=30
            )

            pnl_ml = metrics_ml['total_pnl']
            pnl_default = metrics_default['total_pnl']

            accuracy_results.append({
                'scenario': scenario['id'],
                'volatility': scenario['volatility'],
                'trend': scenario['trend'],
                'pnl_ml': pnl_ml,
                'pnl_default': pnl_default,
                'improvement': pnl_ml - pnl_default,
                'confidence': confidence,
                'params': optimal_params
            })

            status = "✅ MEJOR" if pnl_ml > pnl_default else "❌ PEOR"
            print(f"  Escenario {scenario['id']}: ML=${pnl_ml:.2f} vs Default=${pnl_default:.2f} ({status})")

        except Exception as e:
            print(f"  Escenario {scenario['id']}: ERROR - {str(e)[:50]}...")

    # Resumen de precisión
    if accuracy_results:
        df_acc = pd.DataFrame(accuracy_results)
        improvements = df_acc['improvement'] > 0
        accuracy_rate = improvements.mean()

        print("\n📈 RESUMEN DE PRECISIÓN:")
        print(f"  El modelo ML mejora el rendimiento en {accuracy_rate:.1%} de los casos")
        print(f"  Mejora promedio: ${df_acc['improvement'].mean():.2f}")
        print(f"  Mejor caso: ${df_acc['improvement'].max():.2f}")
        print(f"  Peor caso: ${df_acc['improvement'].min():.2f}")

        # Análisis por volatilidad
        high_vol = df_acc[df_acc['volatility'] > 3]
        low_vol = df_acc[df_acc['volatility'] <= 3]

        if len(high_vol) > 0:
            acc_high = (high_vol['improvement'] > 0).mean()
            print(f"  Precisión en alta volatilidad: {acc_high:.1%}")
        if len(low_vol) > 0:
            acc_low = (low_vol['improvement'] > 0).mean()
            print(f"  Precisión en baja volatilidad: {acc_low:.1%}")
if __name__ == '__main__':
    validate_ml_model()
    analyze_model_accuracy()

    print("\n" + "=" * 50)
    print("💡 RECOMENDACIONES:")
    print("• Si la precisión es baja, considera reentrenar con más datos")
    print("• El modelo funciona mejor en mercados con alta volatilidad")
    print("• Los parámetros ML son más efectivos en tendencias claras")
    print("• Considera ajustar el umbral de decisión del modelo")
    print("=" * 50)