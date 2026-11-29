"""Carga y caché de los datos livianos del dashboard (app_data/, generados con src/datos_dashboard.py)."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "app_data"
VARIABLES = {"vel": "Velocidad (m/s)", "temp": "Temperatura (°C)", "dir_sin": "Dirección (seno)",
             "dir_cos": "Dirección (coseno)"}
NOMBRE_MODELO = {"Gradient_boosting": "Gradient boosting", "PADRE": "PADRE-TCN"}
MODELOS_PRED = ["PADRE", "Transformer", "TCN", "Informer", "KAN", "PatchTST", "STGCN", "GRU", "DLinear", "Chronos",
                "Moirai", "Ridge", "Gradient_boosting", "Persistencia"]


def nombre(m):
    return NOMBRE_MODELO.get(m, m)


@lru_cache(maxsize=1)
def panel():
    """Panel horario: estacion, tiempo, vel, dir_sin, dir_cos, temp (solo horas con datos)."""
    df = pd.read_parquet(DATOS / "panel.parquet")
    df["estacion"] = df["estacion"].astype(str)
    return df


@lru_cache(maxsize=1)
def estaciones():
    df = pd.read_csv(DATOS / "estaciones.csv", dtype={"estacion": str})
    df["etiqueta"] = df.nombre.str.replace(r"\s+-\s*AUT$", "", regex=True).str.strip().str.title() + " (" + \
        df.depto.str.title() + ")"
    return df.set_index("estacion")


@lru_cache(maxsize=1)
def pred2025():
    df = pd.read_parquet(DATOS / "pred2025.parquet")
    df["estacion"] = df["estacion"].astype(str)
    return df


@lru_cache(maxsize=1)
def lideres():
    return pd.read_csv(DATOS / "lideres.csv")


@lru_cache(maxsize=None)
def leer_json(nombre_archivo):
    return json.loads((DATOS / nombre_archivo).read_text(encoding="utf-8"))


def serie_estacion(est, desde=None, hasta=None):
    """Serie horaria de una estación, en una rejilla horaria regular (las horas sin dato quedan como NaN)."""
    df = panel()
    s = df[df.estacion == est].set_index("tiempo").drop(columns="estacion").sort_index()
    if s.empty:
        return s
    s = s.asfreq("h")
    if desde is not None:
        s = s[s.index >= pd.Timestamp(desde)]
    if hasta is not None:
        s = s[s.index <= pd.Timestamp(hasta) + pd.Timedelta(hours=23)]
    return s


def acf(x, rezagos=168):
    """Autocorrelación muestral con datos faltantes (pares completos)."""
    x = np.asarray(x, dtype=float)
    m = np.nanmean(x)
    d = x - m
    var = np.nanmean(d ** 2)
    out = []
    for k in range(1, rezagos + 1):
        a, b = d[:-k], d[k:]
        ok = ~np.isnan(a) & ~np.isnan(b)
        out.append(np.mean(a[ok] * b[ok]) / var if ok.sum() > 10 else np.nan)
    return np.array(out)
