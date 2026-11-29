# %% [markdown]
# # Entregable 3 · Notebook ejecutable
# **PADRE-TCN: regresión por diferencias con anclas diarias para el pronóstico del viento a 24 h.**
# Betzaida Ruiz · Deep Learning, Universidad del Norte · DOI del repositorio: 10.5281/zenodo.24662925
#
# Reproduce los resultados principales del E3 desde los archivos versionados, sin reentrenar:
#
# 1. El modelo exportado (ONNX) y sus propiedades.
# 2. Tabla de líderes desde la tabla maestra (1 452 corridas).
# 3. H1 (superioridad en RMSE), H2 (intervalos) y la equivalencia con la TCN (TOST), recalculada.
# 4. Calibración antes y después de recalibrar, y sensibilidad a la métrica.
# 5. Evaluación ampliada: conjuntos adicionales, curva de muestra y perturbaciones.
# 6. Una predicción en vivo con intervalo al 90 % y su explicación local.
#
# **Cómo correrlo:** desde la raíz del repositorio, con `pip install -r requirements-app.txt scipy matplotlib`,
# `jupyter nbconvert --to notebook --execute notebooks/E3_ejecutable.ipynb`.

# %%
import json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

RAIZ = Path.cwd() if (Path.cwd() / "app_data").exists() else Path.cwd().parent
os.chdir(RAIZ); sys.path.insert(0, str(RAIZ))
DELTA = 0.02
FAMILIA = ["Transformer", "KAN", "TCN", "STGCN", "Chronos", "GRU", "Informer", "DLinear", "Moirai", "PatchTST",
           "Ridge", "Gradient boosting"]
plt.rcParams.update({"figure.figsize": (9, 4), "axes.grid": True, "grid.alpha": 0.3, "font.size": 11})

# %% [markdown]
# ## 1. El modelo exportado
# PADRE-TCN predice cuánto cambia el viento respecto de la misma hora de los 6 días anteriores (anclas), con una
# diferencia antisimétrica $D(a,b) = g(a,b) - g(b,a)$, y combina las 6 correcciones con pesos aprendidos.

# %%
import onnxruntime as ort
meta = json.load(open("artifacts/metadata.json", encoding="utf-8"))
ida = json.load(open("artifacts/ida_y_vuelta.json", encoding="utf-8"))
sesion = ort.InferenceSession("artifacts/padre_v6.onnx", providers=["CPUExecutionProvider"])
print("Entrada:", [(i.name, i.shape) for i in sesion.get_inputs()], "· salidas:", [o.name for o in sesion.get_outputs()])
print("Parámetros:", meta.get("parametros"), "· prueba de ida y vuelta ONNX ↔ PyTorch:",
      {k: v for k, v in ida.items() if not isinstance(v, (list, dict))})

# %%
# Verificación numérica de las propiedades en el modelo entrenado (20 000 ventanas reales; src/verificar_propiedades.py).
# Con PyTorch instalado, `pytest tests/test_original_model.py` corre además las 8 pruebas unitarias.
v = json.load(open("resultados/e3/verificacion_propiedades.json", encoding="utf-8"))
f32 = v["float32"]
print(f"Proposición 1 (antisimetría): max |D(q,a) + D(a,q)| = {f32['max_abs_D_qa_mas_D_aq']} y max |D(a,a)| = {f32['max_abs_D_aa']}")
print(f"Proposición 2 (combinación convexa): pesos > 0 (mínimo {f32['peso_minimo']:.4f}), |Σw − 1| ≤ {f32['max_abs_suma_pesos_menos_1']:.1e}, "
      f"peor violación de la cota {f32['peor_violacion_cota_convexa']:+.4f} (≤ 0: ninguna)")

# %% [markdown]
# ## 2. Tabla de líderes (prueba de 2025, 10 semillas × 4 trimestres)

# %%
tm = pd.read_csv("resultados/e3/tabla_maestra.csv")
ide = tm[(tm.conjunto == "ideam") & tm.semilla.between(1000, 1009)]
por_sem = ide.groupby(["modelo", "semilla"]).rmse.mean().groupby("modelo").agg(["mean", "std"])
det = tm[(tm.conjunto == "ideam") & tm.semilla.isna()].groupby("modelo").rmse.mean()   # baselines deterministas
por_sem = pd.concat([por_sem, pd.DataFrame({"mean": det, "std": 0.0})])
lider = por_sem.loc[[m for m in ["PADRE"] + FAMILIA if m in por_sem.index]].sort_values("mean")
lider.columns = ["RMSE medio (m/s)", "DE entre semillas"]
lider.round(4)

# %%
plt.figure(figsize=(9, 5))
plt.barh(lider.index[::-1], lider.iloc[::-1, 0], xerr=lider.iloc[::-1, 1],
         color=["#C2571A" if m == "PADRE" else "#1F7A80" for m in lider.index[::-1]])
plt.xlim(lider.iloc[:, 0].min() - 0.03, lider.iloc[:, 0].max() + 0.02)
plt.title("RMSE de prueba 2025 (media ± DE entre semillas)"); plt.xlabel("RMSE (m/s)"); plt.show()

# %% [markdown]
# ## 3. Pruebas de hipótesis
# Familia de 12 contrastes, tres pruebas por contraste (Wilcoxon por estación, Diebold–Mariano HLN y bootstrap
# estacionario), Holm y decisión con el máximo de los tres p ajustados (`src/estadistica_e3.py`).

# %%
h1 = pd.read_csv("resultados/e3/estadistica/H1.csv")
h2 = pd.read_csv("resultados/e3/estadistica/H2a.csv")
cols = ["rival", "diferencia", "p_max_holm", "rechaza_las_tres", "efecto_cliff"]
print("H1 (RMSE): PADRE − rival"); print(h1[cols].sort_values("diferencia").round(4).to_string(index=False))
print("\nH2a (Winkler al 90 %): PADRE − rival"); print(h2[cols].sort_values("diferencia").round(4).to_string(index=False))

# %%
# H2b recalculada desde la tabla maestra: TOST del RMSE de PADRE frente a la TCN en los 40 pares (semilla, origen)
a = ide[ide.modelo == "PADRE"].set_index(["semilla", "origen"]).rmse
t = ide[ide.modelo == "TCN"].set_index(["semilla", "origen"]).rmse.reindex(a.index)
d = (a - t).to_numpy()
se = d.std(ddof=1) / np.sqrt(len(d)); gl = len(d) - 1
p_inf = 1 - stats.t.cdf((d.mean() + DELTA) / se, gl); p_sup = stats.t.cdf((d.mean() - DELTA) / se, gl)
ic90 = d.mean() + np.array([-1, 1]) * stats.t.ppf(0.95, gl) * se
print(f"Diferencia media {d.mean():+.4f} m/s, IC 90 % [{ic90[0]:.4f}, {ic90[1]:.4f}], p TOST = {max(p_inf, p_sup):.2e}"
      f" → equivalentes dentro de ±δ: {max(p_inf, p_sup) < 0.05}")

# %% [markdown]
# **Veredicto.** H1 se rechaza: PADRE-TCN no supera a la familia por más de δ (el Transformer es mejor por 0.005 m/s,
# con efecto despreciable). H2 se acepta: es equivalente a la TCN en RMSE y tiene el menor Winkler de la familia en los
# 12 contrastes. R1 y R2 se cumplen y R3 no: tope 4.0, como se planeó.

# %% [markdown]
# ## 4. Calibración y sensibilidad

# %%
cal = pd.read_csv("resultados/e3/calibracion/calibracion.csv")
c = cal.groupby(["modelo", "momento"])[["ece", "cobertura90", "brier"]].mean().unstack()
c.round(4)

# %%
c2 = cal[cal.momento == "después"].groupby("modelo").ece.mean().sort_values()
plt.bar(c2.index, c2.values, color=["#C2571A" if m == "PADRE" else "#1F7A80" for m in c2.index])
plt.xticks(rotation=45, ha="right"); plt.title("ECE después de la recalibración conformal"); plt.ylabel("ECE"); plt.show()
sens = pd.read_csv("resultados/e3/calibracion/sensibilidad_mae.csv")
print("Sensibilidad de H1 al MAE:", "ningún rival entrenado desde cero se supera por más de δ" if
      not sens[~sens.rival.isin(["Chronos", "Moirai"])].supera_delta.any() else "cambia la conclusión")

# %% [markdown]
# ## 5. Evaluación ampliada

# %%
# Puesto de PADRE-TCN en cada conjunto adicional (RMSE medio de sus corridas), entre los 11 modelos evaluados en los
# tres conjuntos (Chronos y Moirai no se corrieron en ellos; desviación declarada en el capítulo 8)
F11 = ["PADRE"] + [m for m in FAMILIA if m not in ("Chronos", "Moirai")]
for conj in ["etth1", "sdwpf", "noaa_kansas"]:
    r = tm[(tm.conjunto == conj) & tm.modelo.isin(F11)].groupby("modelo").rmse.mean().sort_values()
    print(f"{conj:12s}: PADRE-TCN {list(r.index).index('PADRE') + 1}.º de {len(r)} (RMSE {r['PADRE']:.4f})")

# %%
rob = json.load(open("app_data/robustez.json"))
cm = pd.DataFrame(rob["curva_muestra"])
for m, col in [("PADRE", "#C2571A"), ("TCN", "#1F7A80")]:
    g = cm[cm.modelo == m].sort_values("fraccion")
    plt.errorbar(100 * g.fraccion, g["mean"], yerr=g["std"], marker="o", color=col, label=m)
plt.title("RMSE con menos datos de entrenamiento (último trimestre)"); plt.xlabel("% de las ventanas"); plt.ylabel("RMSE (m/s)")
plt.legend(); plt.show()

# %% [markdown]
# ## 6. Predicción en vivo con intervalo y explicación local
# Mismo código que usa el dashboard (`dashboard/inference.py` y `dashboard/explain.py`): ventana de 168 h, escalado
# con la ficha, ONNX Runtime en CPU, intervalo conformal al 90 % y explicación por oclusión.

# %%
from dashboard import explain, inference
r = inference.predecir("0029045000", "2025-11-14 15:00")
print(f"Sabanalarga, emitido el 14-nov-2025 a las 15:00 · pronóstico {r['pred']:.2f} m/s, intervalo 90 % "
      f"[{r['lo']:.2f}, {r['hi']:.2f}], observado {r['observado']:.2f} m/s, latencia {r['latencia_ms']:.1f} ms")
imp, _ = explain.por_hora(inference.escalar(r["ventana"]))
k = np.arange(-167, 1)
plt.bar(k, imp, color=np.where(k % 24 == 0, "#C2571A", "#9FB3BE"), width=1)
plt.title("Explicación local: cambio del pronóstico al borrar cada hora"); plt.xlabel("Horas respecto de la emisión")
plt.ylabel("m/s"); plt.show()
print(f"Peso de la hora actual y la misma hora de los 6 días anteriores: {imp[[167 - 24 * j for j in range(7)]].sum() / imp.sum():.0%}")
