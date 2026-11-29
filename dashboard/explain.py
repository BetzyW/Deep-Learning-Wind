"""Explicación local del pronóstico de PADRE-TCN por oclusión: se borra (se lleva a la media del entrenamiento, 0 en
la escala estandarizada) cada bloque de horas o cada variable y se mide cuánto cambia el pronóstico. Usa solo el
modelo ONNX, así que corre en el servidor sin PyTorch. Complementa los gradientes integrados del libro."""
import numpy as np

from .inference import correr


def por_hora(x, bloque=1):
    """x: (168, 4) escalado. Cambio absoluto del pronóstico al ocluir cada bloque de horas (todas las variables)."""
    base = correr(x[None])[0][0]
    L = x.shape[0]
    lotes = []
    for i in range(0, L, bloque):
        xi = x.copy()
        xi[i:i + bloque] = 0.0
        lotes.append(xi)
    p = correr(np.stack(lotes))[0]
    imp = np.repeat(np.abs(p - base), bloque)[:L]
    return imp, float(base)


def por_variable(x):
    """Cambio absoluto del pronóstico al ocluir cada variable en toda la ventana."""
    base = correr(x[None])[0][0]
    lotes = []
    for j in range(x.shape[1]):
        xi = x.copy()
        xi[:, j] = 0.0
        lotes.append(xi)
    p = correr(np.stack(lotes))[0]
    return np.abs(p - base)
