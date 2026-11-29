"""Robustez ante la reducción del tamaño de muestra (sección 8.8 del enunciado del E3; casilla de 14.5.6).

PADRE-TCN (diseño V6, hiperparámetros congelados) y la TCN del E2 (su configuración final, el benchmark del que parte
PADRE y de tamaño comparable) se reentrenan en el último origen de prueba (2025-10-01) con el 10 %, el 25 % y el 50 %
de las ventanas de ajuste (submuestra aleatoria fija, semilla de muestra 7, la misma regla de `entrenar(frac=…)` usada
en la sensibilidad a la muestra del E2), semillas 1000–1002. El 100 % sale de las corridas confirmatorias y finales ya
hechas (mismas semillas y origen). La parada temprana y la evaluación no cambian.
Análisis exploratorio posterior a la confirmación: no cambia ninguna decisión del protocolo.
Salida: resultados/e3/curva_muestra.csv (una fila por modelo, fracción y semilla). Se reanuda donde quedó.
Uso: python src/curva_muestra_e3.py      (dl_env, GPU)
"""
import json, os, sys, time
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(__file__))
from origen_movil import leer_config, objetivos, pliegues, preparar_panel  # noqa: E402
from modelos_e2 import Datos, entrenar  # noqa: E402
from fase2 import arquitectura  # noqa: E402
from busqueda_arq import anotar, ya_hechos  # noqa: E402

SALIDA = "resultados/e3/curva_muestra.csv"
FRACCIONES = [0.10, 0.25, 0.50]
SEMILLAS = [1000, 1001, 1002]
ORIGEN = "2025-10-01"


def configuraciones():
    c = json.load(open("resultados/e3/PADRE_configuracion.json"))
    arq = {**c["arquitectura"], "w": tuple(c["arquitectura"]["w"]), "b": tuple(c["arquitectura"]["b"])}
    t = json.load(open("resultados/e2/finales/TCN_configuracion.json"))
    return {"PADRE": (arq, c["hp"]), "TCN": (arquitectura(t["arquitectura"]["id"]), t["hp"])}


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cfg = leer_config()
    p = preparar_panel(cfg)
    f = [x for x in pliegues(p, cfg, "prueba") if x["origen"] == ORIGEN][0]
    ev = np.asarray(f["evaluacion"])
    y_ev = objetivos(p, ev)[:, 0]
    datos = Datos(p, f)
    hechos = ya_hechos(SALIDA, "clave")
    for modelo, (arq, hp) in configuraciones().items():
        for frac in FRACCIONES:
            for s in SEMILLAS:
                clave = f"{modelo}|{frac}|{s}"
                if clave in hechos:
                    continue
                r = entrenar(modelo, datos, f, s, hp=arq, lr=hp["lr"], wd=hp["wd"], bs=hp["bs"], epocas=50,
                             paciencia=5, frac=frac)
                err = r["pred"] - y_ev
                fila = dict(clave=clave, modelo=modelo, fraccion=frac, semilla=s, origen=ORIGEN,
                            n_ajuste=int(frac * len(f["ajuste"])), rmse=float(np.sqrt(np.mean(err ** 2))),
                            mae=float(np.mean(np.abs(err))), rmse_parada=r["rmse_parada"],
                            rmse_train=r["historia_train"][-1], epocas=r["epocas"], segundos=round(r["segundos"], 1),
                            fecha=time.strftime("%Y-%m-%d %H:%M"))
                anotar(SALIDA, fila)
                print(f"[{time.strftime('%H:%M')}] {modelo} {frac:.0%} s{s} → RMSE {fila['rmse']:.4f} "
                      f"({fila['segundos']} s)", flush=True)
    # el 100 %: corridas ya hechas
    filas = []
    for modelo, ruta in [("PADRE", "resultados/e3/confirmatorias/V6.csv"), ("TCN", "resultados/e2/finales/TCN.csv")]:
        d = pd.read_csv(ruta)
        d = d[(d.origen == ORIGEN) & d.semilla.isin(SEMILLAS)]
        for _, r in d.iterrows():
            filas.append(dict(clave=f"{modelo}|1.0|{r.semilla}", modelo=modelo, fraccion=1.0, semilla=int(r.semilla),
                              origen=ORIGEN, n_ajuste=len(f["ajuste"]), rmse=r.rmse, mae=r.mae,
                              rmse_parada=r.rmse_parada, rmse_train=r.rmse_train, epocas=r.epocas,
                              segundos=r.segundos, fecha="corridas confirmatorias/finales"))
    tabla = pd.concat([pd.read_csv(SALIDA), pd.DataFrame(filas)]).drop_duplicates("clave", keep="first")
    tabla.to_csv(SALIDA, index=False)
    print(tabla.groupby(["modelo", "fraccion"])[["rmse", "mae"]].agg(["mean", "std"]).round(4).to_string())
    print("Curva de muestra: completo", flush=True)
