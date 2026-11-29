"""Prepara los datos livianos del dashboard (carpeta app_data/) a partir de los resultados del proyecto.

El dashboard no entrena ni importa PyTorch: lee estos archivos y corre PADRE-TCN exportado a ONNX. Todas las cifras
salen de los mismos archivos que usa el libro (tabla maestra, resultados/e3/estadistica, calibración y costo), y una
prueba automática (tests/test_dashboard.py) verifica que coincidan.

Archivos que genera:
  * panel.parquet: panel horario (estación, hora, velocidad, dirección seno/coseno, temperatura), solo filas con datos.
  * estaciones.csv: catálogo de estaciones (nombre, departamento, municipio, coordenadas, altitud) y resumen.
  * pred2025.parquet: prueba de 2025 (215 286 ventanas): observado, pronóstico medio de las 10 semillas de cada
    modelo, std24 y la dispersión de PADRE-TCN.
  * conformal.json: cuantiles conformales por modelo y origen (split entre orígenes, como el protocolo) y el cuantil
    del modelo exportado para la predicción en vivo.
  * lideres.csv: tabla de líderes (RMSE media ± DE entre semillas, MAE, Winkler, cobertura, ECE, costo, MCS).
  * contrastes.json: H1, H2a, ablación, MCS y veredicto; interpretabilidad.json; robustez.json.
Uso: python src/datos_dashboard.py      (ml_env; necesita los datos y las predicciones .npz, que no se versionan)
"""
import glob, json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
SAL = "app_data"
SEM = list(range(1000, 1010))
TOP10 = ["Transformer", "KAN", "TCN", "STGCN", "Chronos", "GRU", "Informer", "DLinear", "Moirai", "PatchTST"]
FUERTES = ["Ridge", "Gradient_boosting"]
FAMILIA_DE = {"Transformer": "Atención", "KAN": "MLP profundo", "TCN": "Convolucional", "STGCN": "Grafos",
              "Chronos": "Preentrenado", "GRU": "Recurrente", "Informer": "Atención", "DLinear": "MLP profundo",
              "Moirai": "Preentrenado", "PatchTST": "Atención", "Ridge": "Lineal (baseline fuerte)",
              "Gradient_boosting": "Árboles (baseline fuerte)", "PADRE": "Modelo original",
              "Persistencia": "Referencia"}
NOMBRE = {"Gradient_boosting": "Gradient boosting", "PADRE": "PADRE-TCN"}


def cuantil_conformal(r, alfa=0.10):
    n = len(r)
    return float(np.quantile(r, min(1.0, np.ceil((n + 1) * (1 - alfa)) / n)))


if __name__ == "__main__":
    from origen_movil import leer_config, pliegues, preparar_panel
    cfg = leer_config()
    p = preparar_panel(cfg)
    os.makedirs(SAL, exist_ok=True)
    h = p.horizontes[0]
    X = p.X.astype(np.float32)

    # 1. panel horario
    ok = ~np.isnan(X).all(1)
    panel = pd.DataFrame(dict(estacion=pd.Categorical(p.estacion[ok]), tiempo=p.tiempo[ok].astype("datetime64[s]"),
                              vel=X[ok, 0], dir_sin=X[ok, 1], dir_cos=X[ok, 2], temp=X[ok, 3]))
    panel.to_parquet(f"{SAL}/panel.parquet", index=False, compression="zstd")

    # 2. catálogo de estaciones
    cat = (pd.read_csv(cfg["panel"], usecols=["CodigoEstacion", "nombre", "depto", "municipio", "lat", "lon", "altitud"],
                       dtype={"CodigoEstacion": str}).drop_duplicates("CodigoEstacion").set_index("CodigoEstacion"))
    res = panel.groupby("estacion", observed=True).vel.agg(horas="count", media="mean", de="std")
    est_ventanas = pd.Series(p.estacion[p.tau]).value_counts()
    cat = cat.join(res, how="right").join(est_ventanas.rename("ventanas_validas"))
    cat["ventanas_validas"] = cat.ventanas_validas.fillna(0).astype(int)
    cat.index.name = "estacion"
    cat.round(4).to_csv(f"{SAL}/estaciones.csv")

    # 3. predicciones de la prueba de 2025 (media de las 10 semillas)
    fs = pliegues(p, cfg, "prueba")
    origen_de = {}
    for f in fs:
        for t in np.asarray(f["evaluacion"]):
            origen_de[int(t)] = f["origen"]
    v = X[:, 0].astype(np.float64)
    modelos = {m: "resultados/e2/finales" for m in TOP10 + FUERTES + ["Persistencia"]}
    modelos["PADRE"] = "resultados/e3/confirmatorias/V6"
    pred, disp = {}, {}
    for m, carpeta in modelos.items():
        base = carpeta if m == "PADRE" else f"{carpeta}/{m}"
        archivos = sorted(glob.glob(f"{base}/*.npz"))
        det = not any("_" in os.path.basename(a)[:-4] for a in archivos)
        acum = {}
        for a in archivos:
            o, _, s = os.path.basename(a)[:-4].partition("_")
            if not det and int(s) not in SEM:
                continue
            z = np.load(a)
            tau = z["tau"].astype(np.int64)
            acum.setdefault(o, []).append((tau, z["pred"].astype(np.float64), z["disp"].astype(np.float64) if "disp" in z else None))
        taus, preds, disps = [], [], []
        for o, lista in sorted(acum.items()):
            tau = lista[0][0]
            assert all((l[0] == tau).all() for l in lista)
            taus.append(tau)
            preds.append(np.mean([l[1] for l in lista], 0))
            if lista[0][2] is not None:
                disps.append(np.mean([l[2] for l in lista], 0))
        tau = np.concatenate(taus)
        pred[m] = pd.Series(np.concatenate(preds), index=tau)
        if disps:
            disp[m] = pd.Series(np.concatenate(disps), index=tau)
        print(m, len(tau), "semillas" if not det else "determinista", flush=True)
    tau = np.sort(pred["PADRE"].index.to_numpy())
    df = pd.DataFrame(dict(estacion=pd.Categorical(p.estacion[tau]), tiempo=p.tiempo[tau].astype("datetime64[s]"),
                           origen=[origen_de[int(t)] for t in tau], y=X[tau + h, 0],
                           std24=np.std(v[tau[:, None] + np.arange(-23, 1)[None, :]], axis=1).astype(np.float32)))
    for m in modelos:
        df[m] = pred[m].reindex(tau).to_numpy().astype(np.float32)
    df["PADRE_disp"] = disp["PADRE"].reindex(tau).to_numpy().astype(np.float32)
    df.to_parquet(f"{SAL}/pred2025.parquet", index=False, compression="zstd")

    # 4. cuantiles conformales (split entre orígenes) con el pronóstico medio
    conf = dict(alfa=0.10, nota="cuantil de |y − pred| / (s + ε) con los otros tres orígenes; ε = 0.1 × media de s",
                modelos={})
    for m in modelos:
        s = np.sqrt(df.PADRE_disp.astype(float) ** 2 + df.std24.astype(float) ** 2) if m == "PADRE" else df.std24.astype(float)
        r_all = np.abs(df.y - df[m]).astype(float)
        conf["modelos"][m] = {}
        for o in sorted(df.origen.unique()):
            otros = df.origen != o
            eps = 0.1 * s[otros].mean()
            conf["modelos"][m][o] = dict(q=cuantil_conformal((r_all[otros] / (s[otros] + eps)).to_numpy()), eps=float(eps))
    # modelo exportado (semilla 1000, origen 2025-10-01): se calibra con sus predicciones de los otros tres orígenes
    cal = []
    for o in ["2025-01-01", "2025-04-01", "2025-07-01"]:
        z = np.load(f"resultados/e3/confirmatorias/V6/{o}_1000.npz")
        t = z["tau"].astype(np.int64)
        s = np.sqrt(z["disp"].astype(float) ** 2 + np.std(v[t[:, None] + np.arange(-23, 1)[None, :]], axis=1) ** 2)
        cal.append((np.abs(X[t + h, 0] - z["pred"]), s))
        r = np.concatenate([c[0] for c in cal]); s_cal = np.concatenate([c[1] for c in cal])
    eps = 0.1 * s_cal.mean()
    conf["onnx"] = dict(q=cuantil_conformal(r / (s_cal + eps)), eps=float(eps), calibracion="V6 semilla 1000, orígenes 2025-01, 04 y 07")
    json.dump(conf, open(f"{SAL}/conformal.json", "w"), indent=1)

    # 5. tabla de líderes
    tm = pd.read_csv("resultados/e3/tabla_maestra.csv")
    tm = tm[(tm.conjunto == "ideam") & tm.semilla.between(1000, 1009)]
    tm["modelo"] = tm.modelo.replace({"Gradient boosting": "Gradient_boosting"})
    por_sem = tm.groupby(["modelo", "semilla"]).rmse.mean().groupby("modelo").agg(rmse_media="mean", rmse_de="std")
    resumen = pd.read_csv("resultados/e3/estadistica/resumen_modelos.csv").set_index("modelo")
    cal = pd.read_csv("resultados/e3/calibracion/calibracion.csv")
    ece = cal[cal.momento == "después"].groupby("modelo").ece.mean()
    costo = pd.read_csv("resultados/e3/costo_cpu.csv").set_index("modelo")
    mem = pd.read_csv("resultados/e3/costo_cuda.csv").set_index("modelo")
    mcs = json.load(open("resultados/e3/estadistica/resumen.json"))["mcs"]
    filas = []
    for m in ["PADRE"] + TOP10 + FUERTES + ["Persistencia"]:
        r = resumen.loc[m] if m in resumen.index else None
        filas.append(dict(
            modelo=NOMBRE.get(m, m), clave=m, grupo=("Modelo original" if m == "PADRE" else "Top 10" if m in TOP10
                                                     else "Baseline fuerte" if m in FUERTES else "Referencia"),
            familia=FAMILIA_DE[m],
            rmse_media=por_sem.rmse_media.get(m, None if r is None else r.rmse), rmse_de=por_sem.rmse_de.get(m, 0.0),
            mae=None if r is None else r.mae, winkler=None if r is None else r.winkler,
            cobertura90=None if r is None else r.cobertura, ece=ece.get(m, np.nan),
            parametros=costo.parametros.get(m, {"Ridge": 673, "Persistencia": 0}.get(m, np.nan)), mflops=costo.mflops_ventana.get(m, np.nan),
            latencia_ms=costo.ms_ventana_lote1.get(m, np.nan), memoria_mb=mem.memoria_pico_mb.get(m, np.nan),
            en_mcs=("sí" if m in mcs["incluidos"] else "no" if m in mcs["excluidos"] else "—")))
    pd.DataFrame(filas).to_csv(f"{SAL}/lideres.csv", index=False)

    # 6. contrastes, interpretabilidad y robustez
    est = json.load(open("resultados/e3/estadistica/resumen.json"))
    cols = ["rival", "diferencia", "p_max_holm", "rechaza_las_tres", "efecto_cliff", "cliff"]
    contr = dict(h1=pd.read_csv("resultados/e3/estadistica/H1.csv")[cols].to_dict("records"),
                 h2a=pd.read_csv("resultados/e3/estadistica/H2a.csv")[cols].to_dict("records"),
                 ablacion=pd.read_csv("resultados/e3/estadistica/ablacion.csv")[["componente", "diferencia", "p_max_holm",
                                                                                 "rechaza_las_tres", "metrica"]].to_dict("records"),
                 mcs=mcs, h2b=est.get("H2b"), sensibilidad_mae=pd.read_csv("resultados/e3/calibracion/sensibilidad_mae.csv")
                 .to_dict("records"))
    json.dump(contr, open(f"{SAL}/contrastes.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    i3 = json.load(open("resultados/e3/interpretabilidad/resultados.json"))
    i2 = json.load(open("resultados/e2/f2a/gpu_resultados.json"))["interpretabilidad"]
    json.dump(dict(variables=i3["variables"], PADRE=i3["interpretabilidad"],
                   Transformer=i2["Transformer"], TCN=i2["TCN"]), open(f"{SAL}/interpretabilidad.json", "w"), default=float)
    curva = pd.read_csv("resultados/e3/curva_muestra.csv")
    json.dump(dict(perturbaciones=i3["robustez"],
                   curva_muestra=curva.groupby(["modelo", "fraccion"]).rmse.agg(["mean", "std"]).reset_index().to_dict("records")),
              open(f"{SAL}/robustez.json", "w"), default=float)

    # 7. muestra para la prueba de consistencia ONNX ↔ PyTorch (300 ventanas del último trimestre, semilla 1000)
    z = np.load("resultados/e3/confirmatorias/V6/2025-10-01_1000.npz")
    idx = np.random.default_rng(0).choice(len(z["tau"]), 300, replace=False)
    t = z["tau"].astype(np.int64)[idx]
    pd.DataFrame(dict(estacion=p.estacion[t], tiempo=p.tiempo[t].astype("datetime64[s]"),
                      pred_pytorch=z["pred"][idx], disp_pytorch=z["disp"][idx])).to_csv(f"{SAL}/onnx_muestra.csv", index=False)
    for a in sorted(os.listdir(SAL)):
        print(a, round(os.path.getsize(f"{SAL}/{a}") / 2 ** 20, 2), "MB")
