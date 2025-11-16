"""
langraph_agent.py
Adaptador inteligente que usa Machine Learning para optimizar parámetros del agente de reglas.
Integra un modelo TensorFlow entrenado para recomendar los mejores parámetros de trading
basados en características del mercado actual.

Clase principal: LangraphRuleAgent
- __init__(self, config=None)
- run(self, price_series) -> (rules_df, pnl_cum, metrics)

El agente usa optimize_params_tf para ajustar dinámicamente:
- stop_buffer_pct: Buffer de stop-loss
- min_hold: Días mínimos de hold
- max_hold: Días máximos de hold
"""
from __future__ import annotations
from typing import Any, Tuple, Dict
import rule_agent
import optimize_params_tf


class LangraphRuleAgent:
    def __init__(self, config: Dict[str, Any] | None = None):
        """Config puede contener parámetros futuros (ej. risk params, modelo alternativo)."""
        self.config = config or {}
        self.use_ml_optimization = self.config.get('use_ml_optimization', True)

    def run(self, price_series, **kwargs):
        """Ejecuta el agente con optimización ML y devuelve (df_signals, pnl_cum, metrics).

        El agente analiza las características del mercado (volatilidad, tendencias, MACD, etc.)
        y recomienda los parámetros óptimos usando un modelo TensorFlow entrenado.
        """
        # Extraer parámetros del simulador (si los proporciona)
        n_positions = kwargs.get('n_positions', 30)
        seed = kwargs.get('seed', 42)

        # Usar optimización ML si está habilitada
        if self.use_ml_optimization:
            try:
                # Obtener parámetros óptimos del modelo ML
                optimal_params, probabilities = optimize_params_tf.infer_best_params(price_series)

                print(f"🤖 ML Optimization: Recommended params: {optimal_params}")

                # Actualizar kwargs con parámetros optimizados
                kwargs['min_hold'] = optimal_params['min_hold']
                kwargs['max_hold'] = optimal_params['max_hold']
                kwargs['stop_buffer_pct'] = optimal_params['stop_buffer_pct']

                # Agregar metadata sobre la optimización
                kwargs['_ml_optimized'] = True
                kwargs['_ml_params'] = optimal_params
                kwargs['_ml_probabilities'] = probabilities

            except Exception as e:
                print(f"⚠️ ML optimization failed: {str(e)[:100]}... Using defaults.")
                kwargs['_ml_optimized'] = False
                kwargs['_ml_error'] = str(e)
        else:
            print("📊 Using default parameters (ML optimization disabled)")
            kwargs['_ml_optimized'] = False

        # Forward simulator parameters al rule_agent subyacente
        return rule_agent.run_agent(price_series, **kwargs)

    def get_optimal_params(self, price_series):
        """Método público para obtener parámetros óptimos sin ejecutar el agente completo."""
        try:
            params, probs = optimize_params_tf.infer_best_params(price_series)
            return params, probs
        except Exception as e:
            print(f"Error getting optimal params: {e}")
            # Retornar parámetros por defecto
            return {
                'stop_buffer_pct': 0.005,
                'min_hold': 1,
                'max_hold': 10
            }, None


# Helper factory to mirror Langraph-style creation
def create_agent(config: Dict[str, Any] | None = None) -> LangraphRuleAgent:
    """Crea un agente inteligente con optimización ML.

    Config options:
    - use_ml_optimization: bool, default True. Habilita optimización ML
    - model_path: str, path alternativo al modelo TF
    """
    return LangraphRuleAgent(config)
