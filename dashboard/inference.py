"""Inferencia en CPU con el modelo exportado (artifacts/padre_v6.onnx): arma la ventana, escala, corre ONNX Runtime y
construye el intervalo conformal al 90 %. Carga bajo demanda con caché de un modelo."""
import json
import time
from functools import lru_cache

import numpy as np
import pandas as pd

from .data import RAIZ, leer_json, serie_estacion

COLUMNAS = ["vel", "dir_sin", "dir_cos", "temp"]
L, H = 168, 24
FIN_ENTRENAMIENTO = pd.Timestamp("2025-10-01")      # el modelo exportado se entrenó con datos anteriores a esta fecha


@lru_cache(maxsize=1)
def metadatos():
    return json.loads((RAIZ / "artifacts" / "metadata.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def sesion():
    import onnxruntime as ort
    return ort.InferenceSession(str(RAIZ / "artifacts" / "padre_v6.onnx"), providers=["CPUExecutionProvider"])


def ventana(est, emision):
    """Ventana de 168 h que termina en la hora de emisión, y el observado 24 h después (o None)."""
    emision = pd.Timestamp(emision).floor("h")
    s = serie_estacion(est, emision - pd.Timedelta(hours=L - 1), emision + pd.Timedelta(hours=H))
    idx = pd.date_range(emision - pd.Timedelta(hours=L - 1), emision, freq="h")
    w = s.reindex(idx)[COLUMNAS] if not s.empty else pd.DataFrame(index=idx, columns=COLUMNAS, dtype=float)
    obj = emision + pd.Timedelta(hours=H)
    y = s.vel.get(obj, np.nan) if not s.empty else np.nan
    return w, (None if pd.isna(y) else float(y))


def escalar(w):
    m = metadatos()["entrada"]
    x = (w[COLUMNAS].to_numpy(dtype=np.float64) - np.array(m["media"])) / np.array(m["desviacion"])
    return np.nan_to_num(x, nan=0.0).astype(np.float32)


def correr(x):
    """x: (lote, 168, 4) ya escalado. Devuelve (pronóstico, dispersión) en m/s."""
    s = sesion()
    nombres = [o.name for o in s.get_outputs()]
    out = s.run(None, {s.get_inputs()[0].name: x})
    r = dict(zip(nombres, out))
    pred = r.get("pronostico", out[0])
    disp = r.get("dispersion", out[1] if len(out) > 1 else np.zeros_like(pred))
    return np.asarray(pred).reshape(-1), np.asarray(disp).reshape(-1)


def avisos(w, emision):
    """Advertencias de entrada fuera de dominio o de baja confianza."""
    a = []
    falt = int(w.vel.isna().sum())
    if falt > 0:
        a.append(f"La ventana tiene {falt} horas sin velocidad medida (de 168). El modelo se entrenó solo con ventanas "
                 "completas: el pronóstico es menos confiable.")
    m = metadatos()["entrada"]
    z = (w[COLUMNAS] - np.array(m["media"])) / np.array(m["desviacion"])
    if np.nanmax(np.abs(z.to_numpy(dtype=float))) > 5:
        a.append("Algún valor de la ventana está a más de 5 desviaciones de la media del entrenamiento: entrada fuera "
                 "del rango habitual.")
    if pd.Timestamp(emision) < FIN_ENTRENAMIENTO:
        a.append("Esta ventana es anterior al 1 de octubre de 2025: el modelo exportado la vio durante el entrenamiento, "
                 "así que no es un pronóstico fuera de muestra.")
    return a


def predecir(est, emision):
    """Predicción en vivo con PADRE-TCN: pronóstico, intervalo conformal al 90 %, latencia y avisos."""
    w, y = ventana(est, emision)
    if w.vel.notna().sum() < 24:
        raise ValueError("La estación no tiene datos suficientes en la semana anterior a esa hora (se necesitan al menos 24 h).")
    x = escalar(w)[None]
    t0 = time.perf_counter()
    pred, disp = correr(x)
    lat = (time.perf_counter() - t0) * 1e3
    std24 = float(np.nanstd(w.vel.to_numpy()[-24:]))
    c = leer_json("conformal.json")["onnx"]
    s = float(np.sqrt(disp[0] ** 2 + std24 ** 2))
    mitad = c["q"] * (s + c["eps"])
    return dict(pred=float(pred[0]), lo=max(0.0, float(pred[0] - mitad)), hi=float(pred[0] + mitad), disp=float(disp[0]),
                latencia_ms=lat, observado=y, ventana=w, avisos=avisos(w, emision))


def intervalo_precalculado(fila, modelo):
    """Intervalo al 90 % de un modelo con predicciones precalculadas (prueba de 2025), con su cuantil del protocolo."""
    c = leer_json("conformal.json")["modelos"][modelo][fila["origen"]]
    s = np.sqrt(fila["PADRE_disp"] ** 2 + fila["std24"] ** 2) if modelo == "PADRE" else fila["std24"]
    mitad = c["q"] * (s + c["eps"])
    return max(0.0, float(fila[modelo] - mitad)), float(fila[modelo] + mitad)
