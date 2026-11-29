"""Calibración probabilística antes y después de la recalibración, y sensibilidad de H1 a la métrica secundaria (MAE).

Cubre dos casillas de la sección 14.5 del enunciado del E3 que el análisis confirmatorio (estadistica_e3.py) no
reportaba: «Calibración (ECE, pendiente e intercepto, Brier) reportada antes y después de la recalibración» (14.5.5) y
«Análisis de sensibilidad de la conclusión a … la métrica secundaria» (14.5.3). Es un análisis posterior a la
confirmación y se declara como tal; no cambia ninguna decisión del protocolo.

Distribución predictiva de cada ventana, para PADRE-TCN y los 12 rivales de la familia (las mismas predicciones de
estadistica_e3.py, semillas 1000–1009, 4 orígenes de 2025):
  * Antes de recalibrar: normal N(pred, σ²) con σ = s + ε, el normalizador del intervalo usado tal cual como desviación
    (PADRE: s = √(disp² + std24²); rivales: s = std24; ε = 0.1 × media de s en la calibración).
  * Después de recalibrar: la recalibración conformal del protocolo, con la distribución empírica completa de los
    residuos normalizados r = (y − pred) / (s + ε) de los otros tres orígenes (misma semilla).
Métricas (sobre todas las ventanas de prueba, promedio de las 10 semillas):
  * ECE de regresión (Kuleshov et al., 2018): media de |frecuencia(PIT ≤ p) − p| en p = 0.05, 0.10, …, 0.95.
  * Cobertura del intervalo central al 90 %.
  * Brier del evento «viento ≥ 6 m/s» con P = 1 − F(6), y su habilidad frente a la climatología de la calibración.
  * Pendiente e intercepto de calibración del evento: regresión logística de la ocurrencia sobre logit(P)
    (calibración perfecta: intercepto 0 y pendiente 1).
Sensibilidad a la métrica secundaria: H1 repetida con el MAE por estación (Wilcoxon pareado, Holm sobre los 12
contrastes), para ver si la conclusión de H1 cambia.
Salida: resultados/e3/calibracion/{calibracion.csv, sensibilidad_mae.csv, resumen.json} y las tablas del libro
book/tablas/e3_calibracion.md y book/tablas/e3_sensibilidad_mae.md.
Uso: python src/calibracion_e3.py      (ml_env; solo CPU)
"""
import glob, json, os, sys
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

sys.path.insert(0, os.path.dirname(__file__))
from estadistica_e2 import holm  # noqa: E402
from estadistica_e3 import FAMILIA, SEMILLAS, CONF, FIN, DELTA  # noqa: E402

SALIDA = "resultados/e3/calibracion"
NIVELES = np.round(np.arange(0.05, 0.951, 0.05), 2)
UMBRAL = 6.0
NOMBRES = {"PADRE": "PADRE-TCN", "Gradient_boosting": "Gradient boosting"}


def logit(q):
    q = np.clip(q, 1e-4, 1 - 1e-4)
    return np.log(q / (1 - q))


def pendiente_intercepto(evento, prob):
    X = sm.add_constant(logit(prob))
    try:
        r = sm.Logit(evento.astype(float), X).fit(disp=0)
        return float(r.params[0]), float(r.params[1])
    except Exception:  # separación perfecta u otro fallo numérico
        return np.nan, np.nan


def metricas(y, pit, p_evento, base_rate):
    evento = y >= UMBRAL
    ece = float(np.mean([abs(np.mean(pit <= q) - q) for q in NIVELES]))
    cob90 = float(np.mean((pit >= 0.05) & (pit <= 0.95)))
    brier = float(np.mean((p_evento - evento) ** 2))
    brier_clim = float(np.mean((base_rate - evento) ** 2))
    a, b = pendiente_intercepto(evento, p_evento)
    return dict(ece=ece, cobertura90=cob90, brier=brier, bss=1 - brier / brier_clim, intercepto=a, pendiente=b)


def cargar_semilla(nombre, carpeta, semilla, y_de, std24_de, combinado):
    det = not glob.glob(f"{carpeta}/{nombre}/*_*.npz")
    por_origen = {}
    for a in sorted(glob.glob(f"{carpeta}/{nombre}/*.npz")):
        o, _, sem = os.path.basename(a)[:-4].partition("_")
        if not det and int(sem) != semilla:
            continue
        z = np.load(a)
        tau, pred = z["tau"].astype(np.int64), z["pred"].astype(np.float64)
        s = std24_de(tau)
        if combinado:
            s = np.sqrt(z["disp"].astype(np.float64) ** 2 + s ** 2)
        por_origen[o] = (tau, pred, y_de(tau), s)
    return por_origen


def evaluar_modelo(nombre, carpeta, y_de, std24_de, est_de, estaciones, combinado=False):
    filas, mae_est = [], []
    for sem in SEMILLAS:
        po = cargar_semilla(nombre, carpeta, sem, y_de, std24_de, combinado)
        assert len(po) == 4, (nombre, sem, len(po))
        Y, PIT_a, PIT_d, PE_a, PE_d, TAU = [], [], [], [], [], []
        base = []
        for o in sorted(po):
            tau, pred, y, s = po[o]
            otros = [k for k in po if k != o]
            s_cal = np.concatenate([po[k][3] for k in otros])
            eps = 0.1 * s_cal.mean()
            r_cal = np.sort(np.concatenate([(po[k][2] - po[k][1]) / (po[k][3] + eps) for k in otros]))
            y_cal = np.concatenate([po[k][2] for k in otros])
            sc = s + eps
            z = (y - pred) / sc
            z6 = (UMBRAL - pred) / sc
            PIT_a.append(stats.norm.cdf(z))
            PIT_d.append(np.searchsorted(r_cal, z, side="right") / len(r_cal))
            PE_a.append(1 - stats.norm.cdf(z6))
            PE_d.append(1 - np.searchsorted(r_cal, z6, side="right") / len(r_cal))
            Y.append(y); TAU.append(tau)
            base.append(np.full(len(y), np.mean(y_cal >= UMBRAL)))
        y = np.concatenate(Y); base = np.concatenate(base)
        filas.append(dict(modelo=nombre, semilla=sem, momento="antes",
                          **metricas(y, np.concatenate(PIT_a), np.concatenate(PE_a), base)))
        filas.append(dict(modelo=nombre, semilla=sem, momento="después",
                          **metricas(y, np.concatenate(PIT_d), np.concatenate(PE_d), base)))
        # MAE por estación (todas las ventanas de los 4 orígenes de esta semilla)
        tau = np.concatenate(TAU)
        pred = np.concatenate([po[o][1] for o in sorted(po)])
        df = pd.DataFrame(dict(e=np.abs(pred - y), est=est_de(tau)))
        mae_est.append(df.groupby("est").e.mean().reindex(estaciones).to_numpy())
    print(f"{nombre}: listo", flush=True)
    return pd.DataFrame(filas), np.nanmean(np.vstack(mae_est), 0)


def fmt(x, d=3):
    return "—" if pd.isna(x) else f"{x:.{d}f}"


if __name__ == "__main__":
    from origen_movil import leer_config, pliegues, preparar_panel
    cfg = leer_config()
    p = preparar_panel(cfg)
    fs = pliegues(p, cfg, "prueba")
    ev = np.concatenate([np.asarray(f["evaluacion"]) for f in fs])
    estaciones = np.unique(p.estacion[ev])
    h = p.horizontes[0]
    v = p.X[:, 0].astype(np.float64)
    y_de = lambda tau: p.X[tau + h, 0].astype(np.float64)                                   # noqa: E731
    std24_de = lambda tau: np.std(v[tau[:, None] + np.arange(-23, 1)[None, :]], axis=1)      # noqa: E731
    est_de = lambda tau: p.estacion[tau]                                                    # noqa: E731
    os.makedirs(SALIDA, exist_ok=True)

    tablas, mae = [], {}
    t, mae["PADRE"] = evaluar_modelo("V6", CONF, y_de, std24_de, est_de, estaciones, combinado=True)
    tablas.append(t.assign(modelo="PADRE"))
    for m in FAMILIA:
        t, mae[m] = evaluar_modelo(m, FIN, y_de, std24_de, est_de, estaciones)
        tablas.append(t)
    cal = pd.concat(tablas, ignore_index=True)
    cal.to_csv(f"{SALIDA}/calibracion.csv", index=False)
    res = cal.groupby(["modelo", "momento"])[["ece", "cobertura90", "brier", "bss", "intercepto", "pendiente"]].mean()

    # sensibilidad de H1 a la métrica secundaria (MAE por estación)
    filas = []
    for m in FAMILIA:
        ok = ~np.isnan(mae["PADRE"]) & ~np.isnan(mae[m])
        d = mae["PADRE"][ok] - mae[m][ok]
        filas.append(dict(rival=m, mae_padre=float(np.mean(mae["PADRE"][ok])), mae_rival=float(np.mean(mae[m][ok])),
                          diferencia=float(d.mean()), wilcoxon_p=float(stats.wilcoxon(d).pvalue), n_estaciones=int(ok.sum())))
    sens = pd.DataFrame(filas)
    sens["wilcoxon_p_holm"] = holm(sens.wilcoxon_p)
    sens["padre_mejor_signif"] = (sens.diferencia < 0) & (sens.wilcoxon_p_holm < 0.05)
    sens["padre_peor_signif"] = (sens.diferencia > 0) & (sens.wilcoxon_p_holm < 0.05)
    sens["supera_delta"] = sens.diferencia < -DELTA
    sens.to_csv(f"{SALIDA}/sensibilidad_mae.csv", index=False)

    resumen = dict(calibracion={f"{a}|{b}": r.round(4).to_dict() for (a, b), r in res.iterrows()},
                   sensibilidad_mae=dict(mejor_signif=sens.loc[sens.padre_mejor_signif, "rival"].tolist(),
                                         peor_signif=sens.loc[sens.padre_peor_signif, "rival"].tolist(),
                                         supera_delta=sens.loc[sens.supera_delta, "rival"].tolist()))
    json.dump(resumen, open(f"{SALIDA}/resumen.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    # tablas del libro
    orden = ["PADRE"] + sorted(FAMILIA, key=lambda m: res.loc[(m, "después"), "ece"])
    lin = ["| Modelo | ECE antes | ECE después | Cobertura 90 % antes | Cobertura 90 % después | Brier antes | Brier después "
           "| Intercepto (después) | Pendiente (después) |", "|---|---|---|---|---|---|---|---|---|"]
    for m in orden:
        a, d = res.loc[(m, "antes")], res.loc[(m, "después")]
        lin.append(f"| {NOMBRES.get(m, m)} | `{fmt(a.ece)}` | `{fmt(d.ece)}` | `{fmt(a.cobertura90)}` | `{fmt(d.cobertura90)}` "
                   f"| `{fmt(a.brier, 4)}` | `{fmt(d.brier, 4)}` | `{fmt(d.intercepto, 2)}` | `{fmt(d.pendiente, 2)}` |")
    open("book/tablas/e3_calibracion.md", "w", encoding="utf-8").write("\n".join(lin) + "\n")
    lin = ["| Rival | MAE de PADRE-TCN | MAE del rival | Diferencia | p Wilcoxon (Holm) | Resultado |", "|---|---|---|---|---|---|"]
    for _, r in sens.sort_values("diferencia").iterrows():
        res_txt = ("PADRE-TCN mejor" if r.padre_mejor_signif else "PADRE-TCN peor" if r.padre_peor_signif
                   else "sin diferencia significativa")
        p_txt = "< 0.001" if r.wilcoxon_p_holm < 0.001 else f"{r.wilcoxon_p_holm:.3f}"
        lin.append(f"| {NOMBRES.get(r.rival, r.rival)} | `{r.mae_padre:.4f}` | `{r.mae_rival:.4f}` | `{r.diferencia:+.4f}` "
                   f"| `{p_txt}` | {res_txt} |")
    open("book/tablas/e3_sensibilidad_mae.md", "w", encoding="utf-8").write("\n".join(lin) + "\n")
    print(res.round(4).to_string())
    print(sens.round(4).to_string())
