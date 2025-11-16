# Reglas de Trading (definidas por el usuario)

Estas reglas están definidas para su uso en el simulador y para referencia. No se muestran gráficamente en la interfaz; están documentadas aquí.

## Definiciones
- `close`: precio de cierre del día.
- `SMA7`: media móvil simple con ventana 7 días.
- `LWMA144`: media móvil lineal (ponderada) con ventana 144 días.
- `SMA400`: media móvil simple con ventana 400 días (usada para determinar la tendencia).

## Reglas
1. Tendencia
   - Si `close > SMA400` → tendencia **alcista** (bull).
   - Si `close < SMA400` → tendencia **bajista** (bear).

2. Señal de trading (decisión de compra/venta)
   - Si `SMA7 < LWMA144` → **SELL** (señal de venta).
   - En caso contrario (es decir, `SMA7 >= LWMA144`) → **BUY** (señal de compra).

## Notas de uso
- Estas reglas son determinísticas y deben calcularse usando únicamente datos pasados (no usar información futura).
- Para backtesting o ejecución real, combinar la regla con controles de gestión de riesgo (tamaño de posición, stop loss, take profit, slippage, coste por transacción).
- Actualmente las señales no se visualizan en la UI; si desea que se muestren como marcadores o se usen para simular operaciones, solicítelo y lo implemento.

## Ejemplo (pseudo-código)
```
for each date t:
    sma7 = SMA(close, window=7)[t]
    lwma144 = LWMA(close, window=144)[t]
    sma400 = SMA(close, window=400)[t]

    if close[t] > sma400:
        trend = 'bull'
    else:
        trend = 'bear'

    if sma7 < lwma144:
        signal = 'SELL'
    else:
        signal = 'BUY'
```

---
Documentado automáticamente por el simulador el 2025-11-15.
