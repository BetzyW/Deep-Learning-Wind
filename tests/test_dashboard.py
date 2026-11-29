"""Pruebas del dashboard: consistencia con el informe, inferencia ONNX y que cada página y callback respondan.
Se omiten solas si faltan las dependencias del dashboard (requirements-app.txt)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))          # app.py, pages/ y dashboard/ están en la raíz del repositorio
pytest.importorskip("onnxruntime")


def test_tabla_de_lideres_coincide_con_el_informe():
    """Las cifras del dashboard salen de la misma tabla maestra y del mismo resumen estadístico que usa el libro."""
    lid = pd.read_csv(RAIZ / "app_data" / "lideres.csv").set_index("clave")
    tm = pd.read_csv(RAIZ / "resultados" / "e3" / "tabla_maestra.csv")
    tm = tm[(tm.conjunto == "ideam") & tm.semilla.between(1000, 1009)]
    res = pd.read_csv(RAIZ / "resultados" / "e3" / "estadistica" / "resumen_modelos.csv").set_index("modelo")
    for m in ["PADRE", "Transformer", "TCN", "DLinear", "Moirai"]:
        rm = tm[tm.modelo == m].groupby("semilla").rmse.mean().mean()
        assert abs(lid.loc[m, "rmse_media"] - rm) < 1e-9
        assert abs(lid.loc[m, "winkler"] - res.loc[m, "winkler"]) < 1e-9
        assert abs(lid.loc[m, "mae"] - res.loc[m, "mae"]) < 1e-9


def test_onnx_reproduce_las_predicciones_de_pytorch():
    """El modelo exportado da, sobre el panel del dashboard, las mismas predicciones que PyTorch (semilla 1000)."""
    from dashboard import inference
    m = pd.read_csv(RAIZ / "app_data" / "onnx_muestra.csv", dtype={"estacion": str}, parse_dates=["tiempo"]).head(60)
    x = np.stack([inference.escalar(inference.ventana(r.estacion, r.tiempo)[0]) for r in m.itertuples()])
    pred, disp = inference.correr(x)
    assert np.max(np.abs(pred - m.pred_pytorch.to_numpy())) < 1e-3
    assert np.max(np.abs(disp - m.disp_pytorch.to_numpy())) < 1e-3


def test_prediccion_en_vivo_e_intervalo():
    from dashboard import explain, inference
    r = inference.predecir("0029045000", "2025-11-14 15:00")
    assert 0 < r["lo"] <= r["pred"] <= r["hi"]
    assert r["observado"] is not None and r["avisos"] == []
    imp, base = explain.por_hora(inference.escalar(r["ventana"]))
    assert imp.shape == (168,) and abs(base - r["pred"]) < 1e-5
    assert inference.predecir("0029045000", "2025-06-14 15:00")["avisos"]      # ventana del entrenamiento: avisa


def test_paginas_y_callbacks():
    pytest.importorskip("dash")
    import dash
    import app  # noqa: F401  (registra las páginas)
    from pages import eda, modelos
    for p in dash.page_registry.values():
        assert p["layout"]() is not None
    assert len(eda.actualizar(["0029045000"], None, "vel", [2020, 2025], None, None)) == 7
    out = modelos.pronosticar(1, "0029045000", "2025-11-14", 15, "PADRE")
    assert out[0] is not None and out[4] == []
    out = modelos.pronosticar(1, "0029045000", "2021-01-01", 0, "Transformer")   # sin precalculado: mensaje, no error
    assert out[4].color == "danger"
    assert len(modelos.diagnostico("TCN")) == 4
