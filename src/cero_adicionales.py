"""Chronos y Moirai sin entrenar (cero disparos) en los conjuntos adicionales: une sus métricas por origen en
resultados/e3/adicionales/{conjunto}/cero.csv, con el mismo formato que baselines.csv (una fila por origen, sin
semilla: son deterministas en el sentido del protocolo, una corrida por origen).

Fuentes (29-nov-2026, `preentrenados.py --config configs/e3_{conjunto}.json --etapa prueba`, mismas ventanas que los
demás modelos):
  * Moirai: Colab, Tesla T4, lote 256. Predicciones por ventana en Google Drive
    (DL_viento/resultados/e3/adicionales/{conjunto}/cero/Moirai_prueba_*.npz); métricas en
    resultados/e3/adicionales/cero_colab/moirai_resumen.json, calculadas en Colab desde esas predicciones.
  * Chronos: en el PC (RTX 4060 Ti, entorno aparte con chronos-forecasting), lote 32 porque con 256 se quedó sin
    memoria en la T4. Predicciones en resultados/e3/adicionales/{conjunto}/cero/Chronos_prueba_*.npz.
Métricas: RMSE y MAE del pronóstico puntual (mediana de las trayectorias) y cobertura del intervalo 0.1–0.9.
Uso: python src/cero_adicionales.py      (ml_env)
"""
import glob, json, os
import numpy as np
import pandas as pd

A = "resultados/e3/adicionales"
CONJUNTOS = ["etth1", "sdwpf", "noaa_kansas"]

if __name__ == "__main__":
    moirai = json.load(open(f"{A}/cero_colab/moirai_resumen.json", encoding="utf-8"))
    for c in CONJUNTOS:
        filas = []
        for r in moirai["filas"]:
            if r["c"] == c:
                o = r["f"][-14:-4]
                filas.append(dict(modelo="Moirai", origen=o, n=r["n"], rmse=r["rmse"], mae=r["mae"],
                                  cobertura_80=r["cob80"], gpu="Tesla T4 (Colab)"))
        resumen = {f["origen"]: f for f in json.load(open(f"{A}/{c}/cero/Chronos_prueba.json", encoding="utf-8"))}
        for a in sorted(glob.glob(f"{A}/{c}/cero/Chronos_prueba_*.npz")):
            z = np.load(a)
            o = os.path.basename(a)[-14:-4]
            obj = np.load(f"{A}/{c}/objetivos_{o}.npz")
            assert np.array_equal(z["tau"], obj["tau"]), f"ventanas distintas en {c} {o}"
            e = z["q"][:, 1] - z["y"]
            filas.append(dict(modelo="Chronos", origen=o, n=len(e), rmse=float(np.sqrt(np.mean(e ** 2))),
                              mae=float(np.mean(np.abs(e))),
                              cobertura_80=float(np.mean((z["y"] >= z["q"][:, 0]) & (z["y"] <= z["q"][:, 2]))),
                              segundos=resumen[o]["segundos"], gpu=resumen[o]["gpu"]))
        d = pd.DataFrame(filas)
        assert len(d) == 4, f"{c}: se esperaban 2 orígenes × 2 modelos y hay {len(d)} filas"
        d.insert(0, "clave", d.modelo + "|" + d.origen)
        d.insert(1, "conjunto", c)
        d.to_csv(f"{A}/{c}/cero.csv", index=False)
        print(d[["modelo", "origen", "n", "rmse", "mae", "cobertura_80"]].round(4).to_string(index=False))
