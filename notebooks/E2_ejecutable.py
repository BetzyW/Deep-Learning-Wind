# %% [markdown]
# # Entregable 2 · Notebook ejecutable
# **Benchmark de 10 modelos para el pronóstico de la velocidad del viento a 24 h (IDEAM, Caribe colombiano).**
# Betzaida Ruiz · Deep Learning, Universidad del Norte.
#
# Este notebook reproduce los resultados principales del E2 a partir de los archivos versionados del repositorio,
# sin reentrenar (los entrenamientos costaron decenas de horas de GPU; el código que los genera está en `src/`):
#
# 1. Datos y EDA (panel horario del dashboard, `app_data/panel.parquet`).
# 2. Replicación del paper guía (DLinear en ETTh1).
# 3. Tabla principal del benchmark desde las métricas por corrida (`resultados/e2/finales/*.csv`).
# 4. Pruebas estadísticas recalculadas (Wilcoxon por estación con Holm frente a Ridge).
# 5. Errores: R², sesgo con viento fuerte y distribución del error (`app_data/pred2025.parquet`).
# 6. Sobreajuste: brecha entre entrenamiento y validación, y la muestra reducida sugerida por el profesor.
#
# **Cómo correrlo:** desde la raíz del repositorio, con `pip install -r requirements-app.txt scipy matplotlib`,
# `jupyter nbconvert --to notebook --execute notebooks/E2_ejecutable.ipynb`.

# %%
# Configuración: rutas, semillas y estilo de las figuras
import json, os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

RAIZ = Path.cwd() if (Path.cwd() / "app_data").exists() else Path.cwd().parent   # funciona desde la raíz o desde notebooks/
os.chdir(RAIZ)
SEM_E2 = range(1000, 1006)          # semillas declaradas en el preregistro del E2
DELTA = 0.02                        # margen de relevancia práctica (m/s)
plt.rcParams.update({"figure.figsize": (9, 4), "axes.grid": True, "grid.alpha": 0.3, "font.size": 11})
print("Raíz del repositorio:", RAIZ)

# %% [markdown]
# ## 1. Datos y EDA
# Panel horario de las estaciones automáticas del IDEAM (2020–2025): velocidad, dirección (seno y coseno) y temperatura.

# %%
panel = pd.read_parquet("app_data/panel.parquet")
est = pd.read_csv("app_data/estaciones.csv", dtype={"estacion": str})
print(f"Horas con datos: {len(panel):,} · estaciones: {panel.estacion.nunique()} · "
      f"de {panel.tiempo.min():%Y-%m-%d} a {panel.tiempo.max():%Y-%m-%d}")
v = panel.vel.dropna()
print(f"Velocidad: media {v.mean():.2f} m/s, mediana {v.median():.2f}, desviación estándar {v.std():.2f}, "
      f"asimetría {stats.skew(v):+.2f}, horas ≥ 6 m/s {100 * (v >= 6).mean():.1f} %")

# %%
# Distribución de la variable objetivo y ciclo diario
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].hist(v, bins=np.arange(0, 12.25, 0.25), color="#9FB3BE")
ax[0].axvline(v.mean(), color="k", label=f"media {v.mean():.2f}")
ax[0].axvline(v.median(), color="k", ls=":", label=f"mediana {v.median():.2f}")
ax[0].set(title="Distribución de la velocidad horaria", xlabel="Velocidad (m/s)", ylabel="Horas"); ax[0].legend()
por_hora = panel.assign(h=panel.tiempo.dt.hour).groupby(["estacion", "h"]).vel.mean().unstack()
ax[1].fill_between(range(24), por_hora.quantile(0.25), por_hora.quantile(0.75), color="#9FB3BE", alpha=0.5, label="rango intercuartil")
ax[1].plot(range(24), por_hora.median(), color="#14232E", lw=2.5, label="mediana de las estaciones")
ax[1].set(title="Ciclo diario", xlabel="Hora del día", ylabel="Velocidad media (m/s)"); ax[1].legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# **Interpretación.** La campana está cargada a la izquierda (vientos suaves) con una cola larga de vientos fuertes, y
# el viento sigue un ciclo diario marcado: sube en la tarde y baja de madrugada. Esto explica por qué la persistencia
# es exigente y por qué los modelos subestiman la cola.

# %%
# Autocorrelación media entre estaciones hasta 168 h
def acf(x, rezagos=168):
    d = x - np.nanmean(x); var = np.nanmean(d ** 2); out = []
    for k in range(1, rezagos + 1):
        a, b = d[:-k], d[k:]; ok = ~np.isnan(a) & ~np.isnan(b)
        out.append(np.mean(a[ok] * b[ok]) / var)
    return np.array(out)

acfs = []
for e, g in panel.groupby("estacion"):
    s = g.set_index("tiempo").vel.sort_index().asfreq("h")
    if s.notna().sum() > 24 * 60:
        acfs.append(acf(s.to_numpy()))
a = np.nanmedian(acfs, 0)
k = np.arange(1, 169)
plt.bar(k, a, color=np.where(k % 24 == 0, "#C2571A", "#9FB3BE"), width=1)
plt.title(f"Autocorrelación mediana de {len(acfs)} estaciones"); plt.xlabel("Rezago (horas)"); plt.ylabel("ACF"); plt.show()
print("ACF en 24, 48, …, 168 h:", np.round(a[23::24], 2))

# %% [markdown]
# ## 2. Replicación del paper guía (DLinear en ETTh1)

# %%
rep = json.load(open("resultados/e2/replicacion_dlinear.json"))
mse = np.array([c["mse"] for c in rep["corridas"]])
ic = stats.t.interval(0.95, len(mse) - 1, mse.mean(), stats.sem(mse))
print(f"MSE de la réplica: {mse.mean():.3f} (IC 95 % [{ic[0]:.3f}, {ic[1]:.3f}], {len(mse)} semillas) · artículo: 0.375")
print("Criterio de éxito: el valor del artículo dentro del IC o diferencia < 0.01 →",
      (ic[0] <= 0.375 <= ic[1]) or abs(mse.mean() - 0.375) < 0.01)

# %% [markdown]
# ## 3. Tabla principal del benchmark
# RMSE y MAE de prueba (4 trimestres de 2025) por corrida, promediados por semilla y luego entre las 6 semillas declaradas.

# %%
filas = []
for f in sorted(Path("resultados/e2/finales").glob("*.csv")):
    d = pd.read_csv(f)
    d = d[d.semilla.isin(SEM_E2)]
    por_sem = d.groupby("semilla")[["rmse", "mae"]].mean()
    filas.append(dict(modelo=f.stem, rmse=por_sem.rmse.mean(), rmse_de=por_sem.rmse.std(), mae=por_sem.mae.mean(),
                      corridas=len(d), parametros=int(d.parametros.iloc[0])))
tabla = pd.DataFrame(filas).sort_values("rmse").reset_index(drop=True)
tabla.round(4)

# %%
plt.figure(figsize=(9, 5))
plt.barh(tabla.modelo[::-1], tabla.rmse[::-1], xerr=tabla.rmse_de[::-1], color="#1F7A80")
plt.xlim(tabla.rmse.min() - 0.03, tabla.rmse.max() + 0.02)
plt.title("RMSE de prueba (media ± DE entre semillas)"); plt.xlabel("RMSE (m/s)"); plt.show()

# %% [markdown]
# ## 4. Pruebas estadísticas recalculadas
# H1 del E2: ¿algún modelo del Top 10 supera a Ridge por más de δ? Wilcoxon pareado sobre el RMSE de las 62 estaciones,
# con corrección de Holm, y comparación con lo publicado en el libro (`familia_F1.csv`).

# %%
def holm(p):
    p = np.asarray(p); orden = np.argsort(p); m = len(p); aj = np.empty(m); acumulado = 0
    for i, j in enumerate(orden):
        acumulado = max(acumulado, min(1, (m - i) * p[j])); aj[j] = acumulado
    return aj

rpe = pd.read_csv("resultados/e2/estadistica/rmse_por_estacion.csv", dtype={"estacion": str}).set_index("estacion")
top10 = ["Transformer", "KAN", "TCN", "STGCN", "Chronos", "GRU", "Informer", "DLinear", "Moirai", "PatchTST"]
res = []
for m in top10:
    d = (rpe[m] - rpe["Ridge"]).dropna()
    res.append(dict(modelo=m, diferencia_media=d.mean(), p=stats.wilcoxon(d).pvalue))
res = pd.DataFrame(res)
res["p_holm"] = holm(res.p)
res["mejor_que_Ridge"] = (res.diferencia_media < 0) & (res.p_holm < 0.05)
res["supera_por_mas_de_delta"] = res.diferencia_media < -DELTA
libro = pd.read_csv("resultados/e2/estadistica/familia_F1.csv")
print("Máxima diferencia entre el p recalculado y el del libro:",
      float(np.max(np.abs(res.set_index("modelo").p - libro[libro.rival == "Ridge"].set_index("modelo").wilcoxon_p.reindex(res.modelo)))))
res.round(4)

# %% [markdown]
# **Resultado (H1 se rechaza).** Varios modelos ganan a Ridge con significancia, pero ninguna diferencia supera δ = 0.02 m/s.

# %% [markdown]
# ## 5. Errores: R², sesgo con viento fuerte y distribución
# Pronóstico medio de las 10 semillas en las 215 286 ventanas de prueba de 2025.

# %%
p = pd.read_parquet("app_data/pred2025.parquet")
mods = ["Transformer", "TCN", "Informer", "STGCN", "KAN", "PatchTST", "GRU", "DLinear", "Chronos", "Moirai", "Ridge", "Persistencia"]
fuerte = p.y >= 6
err = []
for m in mods:
    e = p[m] - p.y
    err.append(dict(modelo=m, rmse=np.sqrt((e ** 2).mean()), mae=e.abs().mean(),
                    r2=1 - (e ** 2).sum() / ((p.y - p.y.mean()) ** 2).sum(), sesgo=e.mean(), sesgo_viento_fuerte=e[fuerte].mean()))
pd.DataFrame(err).sort_values("rmse").round(3)

# %%
e = p.Transformer - p.y
plt.hist(e, bins=np.arange(-6, 6.01, 0.2), density=True, color="#9FB3BE", label=f"todas: media {e.mean():+.2f}, DE {e.std():.2f}")
plt.hist(e[fuerte], bins=np.arange(-6, 6.01, 0.2), density=True, color="#C2571A", alpha=0.7,
         label=f"viento ≥ 6 m/s: media {e[fuerte].mean():+.2f}, DE {e[fuerte].std():.2f}")
plt.axvline(0, color="k"); plt.legend(); plt.title("Error del Transformer (pronóstico − observado)"); plt.xlabel("m/s"); plt.show()

# %% [markdown]
# **Interpretación (H3 se cumple).** En promedio el error está centrado en cero, pero con viento fuerte la campana se
# corre a la izquierda: todos los modelos subestiman los vientos de 6 m/s o más.

# %% [markdown]
# ## 6. Sobreajuste: respuesta a la observación del profesor

# %%
brecha = []
for m in ["MLP", "CNN", "LSTM", "Transformer"]:
    d = pd.read_csv(f"resultados/e2/finales/{m}.csv")
    d = d[d.semilla.between(1000, 1009)]          # las 40 corridas (10 semillas × 4 orígenes), como en el libro
    # gap_ratio del curso: |RMSE de entrenamiento − RMSE de parada| / RMSE de parada
    brecha.append(dict(modelo=m, gap_ratio_mediano=((d.rmse_train - d.rmse_parada).abs() / d.rmse_parada).median()))
print(pd.DataFrame(brecha).round(3).to_string(index=False))
b = pd.read_csv("resultados/tsxv/busqueda.csv")
print("\nMuestra reducida (Los Garzones, 12 000 h, forward chaining): % de configuraciones con gap_ratio < 0.15")
print((b.groupby("entrada").gap_ratio.apply(lambda g: 100 * (g < 0.15).mean())).round(0).to_string())

# %% [markdown]
# **Interpretación.** La brecha entre validación y entrenamiento bajó de 6–8 % en el E1 a 2–4 % en el E2. Con la
# muestra reducida, ninguna red que ve una semana completa pasa el filtro: con pocos datos se sobreajustan, por eso el
# benchmark se hizo con el panel completo.
