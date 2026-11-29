"""Reproducción independiente del E3 (sección 14.5.7 y Apéndice A.5 del enunciado).

Pensado para que lo corra una persona ajena al código, de preferencia dentro del contenedor (`Dockerfile`):
  1. `--tabla` (CPU): recalcula el RMSE y el MAE de las 40 corridas confirmatorias de PADRE-TCN (V6) directamente desde
     las predicciones guardadas (.npz) y el panel, por un camino distinto al de `confirmatorias_padre.py`, y reporta la
     discrepancia máxima frente a resultados/e3/confirmatorias/V6.csv. También recalcula el RMSE medio de PADRE-TCN y
     de los 12 rivales de la familia y lo compara con resultados/e3/estadistica/resumen_modelos.csv.
  2. `--reentrenar` (GPU, unos 3 minutos): vuelve a entrenar desde cero PADRE-TCN (V6, semilla 1000, origen 2025-01-01)
     con el código y la configuración congelados, y compara el RMSE y las predicciones con los guardados.
Salida: resultados/e3/reproduccion/{tabla.json, tabla_recalculada.csv, reentrenada.json}
Uso: python src/reproducir_e3.py --tabla      |   python src/reproducir_e3.py --reentrenar
"""
import argparse, glob, json, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
SALIDA = "resultados/e3/reproduccion"
CONF = "resultados/e3/confirmatorias"


def tabla():
    from origen_movil import leer_config, preparar_panel
    p = preparar_panel(leer_config())
    y_todo = p.X[:, 0].astype(np.float64)
    h = p.horizontes[0]
    reg = pd.read_csv(f"{CONF}/V6.csv")
    filas = []
    for r in reg.itertuples():
        z = np.load(f"{CONF}/V6/{r.origen}_{r.semilla}.npz")
        e = z["pred"].astype(np.float64) - y_todo[z["tau"].astype(np.int64) + h]
        filas.append(dict(origen=r.origen, semilla=r.semilla, rmse_registrado=r.rmse,
                          rmse_recalculado=float(np.sqrt(np.mean(e ** 2))), mae_registrado=r.mae,
                          mae_recalculado=float(np.mean(np.abs(e)))))
    t = pd.DataFrame(filas)
    t["dif_rmse"] = (t.rmse_recalculado - t.rmse_registrado).abs()
    t["dif_mae"] = (t.mae_recalculado - t.mae_registrado).abs()
    t.to_csv(f"{SALIDA}/tabla_recalculada.csv", index=False)
    # RMSE medio por modelo (media de las 40 corridas) frente al resumen del análisis estadístico
    medias = {"PADRE": float(t.rmse_recalculado.mean())}
    for ruta in sorted(glob.glob("resultados/e2/finales/*.csv")):
        m = os.path.basename(ruta)[:-4]
        d = pd.read_csv(ruta)
        d = d[d.semilla.between(1000, 1009)]
        rm = []
        for r in d.itertuples():
            z = np.load(f"resultados/e2/finales/{m}/{r.origen}_{r.semilla}.npz")
            e = z["pred"].astype(np.float64) - y_todo[z["tau"].astype(np.int64) + h]
            rm.append(np.sqrt(np.mean(e ** 2)))
        medias[m] = float(np.mean(rm))
    res = dict(corridas_padre=int(len(t)), discrepancia_max_rmse=float(t.dif_rmse.max()),
               discrepancia_max_mae=float(t.dif_mae.max()), rmse_medio_recalculado=medias)
    ref = "resultados/e3/estadistica/resumen_modelos.csv"
    if os.path.exists(ref):
        rr = pd.read_csv(ref)
        col = "modelo" if "modelo" in rr.columns else rr.columns[0]
        rr = rr.set_index(col)
        if "rmse" in rr.columns:
            comunes = [m for m in medias if m in rr.index]
            res["discrepancia_max_rmse_medio_vs_resumen"] = float(max(abs(medias[m] - rr.loc[m, "rmse"]) for m in comunes)) \
                if comunes else None
    json.dump(res, open(f"{SALIDA}/tabla.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


def reentrenar():
    import torch
    from origen_movil import leer_config, objetivos, pliegues, preparar_panel
    from modelos_e2 import Datos, entrenar
    cfg = leer_config()
    p = preparar_panel(cfg)
    origen, semilla = "2025-01-01", 1000
    f = [x for x in pliegues(p, cfg, "prueba") if x["origen"] == origen][0]
    c = json.load(open("resultados/e3/PADRE_configuracion.json"))
    arq = {**c["arquitectura"], "w": tuple(c["arquitectura"]["w"]), "b": tuple(c["arquitectura"]["b"])}
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    datos = Datos(p, f)
    y_ev = objetivos(p, f["evaluacion"])[:, 0]
    r = entrenar("PADRE", datos, f, semilla, hp=arq, lr=c["hp"]["lr"], wd=c["hp"]["wd"], bs=c["hp"]["bs"],
                 epocas=50, paciencia=5)
    orig = pd.read_csv(f"{CONF}/V6.csv").set_index("clave").loc[f"{origen}|{semilla}"]
    z = np.load(f"{CONF}/V6/{origen}_{semilla}.npz")
    res = dict(origen=origen, semilla=semilla, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
               rmse_original=float(orig.rmse), rmse_reentrenado=float(np.sqrt(np.mean((r["pred"] - y_ev) ** 2))),
               epocas_original=int(orig.epocas), epocas_reentrenado=int(r["epocas"]),
               max_dif_prediccion=float(np.max(np.abs(r["pred"] - z["pred"]))), fecha=time.strftime("%Y-%m-%d %H:%M"))
    res["dif_rmse"] = res["rmse_reentrenado"] - res["rmse_original"]
    json.dump(res, open(f"{SALIDA}/reentrenada.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tabla", action="store_true")
    ap.add_argument("--reentrenar", action="store_true")
    a = ap.parse_args()
    os.makedirs(SALIDA, exist_ok=True)
    if a.tabla:
        tabla()
    if a.reentrenar:
        reentrenar()
    if not (a.tabla or a.reentrenar):
        ap.print_help()
