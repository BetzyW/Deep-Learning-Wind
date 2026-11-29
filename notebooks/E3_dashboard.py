# %% [markdown]
# # Entregable 3 · Notebook ejecutable del dashboard (Render)
# **Dashboard en Dash Plotly del pronóstico del viento a 24 h, desplegado en Render.**
# Betzaida Ruiz · Deep Learning, Universidad del Norte.
#
# - **URL pública:** ver la celda «Despliegue en Render» al final.
# - **Código:** `app.py` (punto de entrada, expone `server` para gunicorn), `pages/` (Contexto, EDA, Modelos y Modelo
#   original), `dashboard/` (datos, inferencia ONNX, explicaciones y figuras), `app_data/` (datos livianos) y
#   `artifacts/padre_v6.onnx` (modelo exportado). Despliegue: `render.yaml` y `requirements-app.txt`.
#
# Este notebook ejecuta el mismo código del dashboard: carga la aplicación, recorre sus páginas, corre la predicción en
# vivo con su intervalo y su explicación local, verifica la consistencia con el informe, hace la prueba de humo contra
# un servidor local y, al final, abre el dashboard dentro del notebook.
#
# **Cómo correrlo:** desde la raíz del repositorio, con `pip install -r requirements-app.txt requests`.

# %%
import os, sys, threading, time
from pathlib import Path
RAIZ = Path.cwd() if (Path.cwd() / "app.py").exists() else Path.cwd().parent
os.chdir(RAIZ); sys.path.insert(0, str(RAIZ))
import pandas as pd
import plotly.io as pio
pio.renderers.default = "notebook_connected"      # figuras interactivas en el notebook

# %% [markdown]
# ## 1. La aplicación y sus páginas

# %%
import dash
import app as aplicacion
for p in dash.page_registry.values():
    print(f"{p['path']:<18} {p['name']:<16} (módulo {p['module']})")
print("Servidor WSGI para gunicorn:", type(aplicacion.server).__name__)

# %% [markdown]
# ## 2. Datos livianos y consistencia con el informe
# Las cifras del dashboard salen de la misma tabla maestra y del mismo resumen estadístico que el libro.

# %%
from dashboard.data import lideres
lid = lideres().set_index("clave")
tm = pd.read_csv("resultados/e3/tabla_maestra.csv")
tm = tm[(tm.conjunto == "ideam") & tm.semilla.between(1000, 1009)]
for m in ["PADRE", "Transformer", "TCN"]:
    rm = tm[tm.modelo == m].groupby("semilla").rmse.mean().mean()
    print(f"{m:12s} dashboard {lid.loc[m, 'rmse_media']:.6f} · tabla maestra {rm:.6f} · iguales: {abs(lid.loc[m, 'rmse_media'] - rm) < 1e-9}")
lid[["modelo", "grupo", "rmse_media", "rmse_de", "winkler", "cobertura90", "ece", "latencia_ms", "en_mcs"]].round(4)

# %% [markdown]
# ## 3. Predicción en vivo (como en la página Modelos)

# %%
from dashboard import explain, inference, plots
r = inference.predecir("0029045000", "2025-11-14 15:00")
print(f"PADRE-TCN · {r['pred']:.2f} m/s, intervalo 90 % [{r['lo']:.2f}, {r['hi']:.2f}], observado {r['observado']:.2f}, "
      f"latencia {r['latencia_ms']:.1f} ms, avisos: {r['avisos'] or 'ninguno'}")
plots.pronostico(r["ventana"], r, "PADRE-TCN").show()

# %%
imp, _ = explain.por_hora(inference.escalar(r["ventana"]))
plots.importancia_horas(imp, "Explicación local: cuánto cambia el pronóstico al borrar cada hora").show()

# %%
# Aviso de entrada fuera de dominio: una ventana del periodo de entrenamiento
print(inference.predecir("0029045000", "2025-06-14 15:00")["avisos"])

# %% [markdown]
# ## 4. Gráficos de las páginas EDA y Modelos

# %%
from pages import eda, modelos
figs = eda.actualizar(["0029045000"], None, "vel", [2020, 2025], None, None)
figs[0].show(); figs[1].show()

# %%
modelos.figura_pareto().show()

# %% [markdown]
# ## 5. Prueba de humo contra un servidor local
# Arranca el dashboard en un hilo y corre `src/prueba_humo.py`: visita cada página y lanza una predicción en vivo y una
# precalculada por el mismo endpoint que usa el navegador.

# %%
import subprocess
hilo = threading.Thread(target=lambda: aplicacion.app.run(port=8051, debug=False), daemon=True)
hilo.start(); time.sleep(4)
salida = subprocess.run([sys.executable, "src/prueba_humo.py", "http://127.0.0.1:8051"], capture_output=True, text=True,
                        encoding="utf-8")
print(salida.stdout)

# %% [markdown]
# ## 6. Despliegue en Render
# El servicio se crea desde `render.yaml` (Blueprint): construcción `pip install -r requirements-app.txt`, inicio
# `gunicorn app:server --workers 1 --threads 2 --timeout 120`, Python 3.11.9, plan gratuito. Cada push a `main`
# vuelve a desplegar. El plan gratuito se suspende tras un rato sin visitas: el primer acceso puede tardar un minuto.

# %%
URL_RENDER = "https://viento-dl.onrender.com"     # URL pública del servicio
try:
    import requests
    t0 = time.time(); rr = requests.get(URL_RENDER, timeout=120)
    print(f"{URL_RENDER} → HTTP {rr.status_code} en {time.time() - t0:.1f} s")
except Exception as e:
    print("No se pudo consultar la URL pública desde este equipo:", e)

# %% [markdown]
# ## 7. El dashboard dentro del notebook
# La celda siguiente abre la aplicación completa en el notebook (o en http://127.0.0.1:8052).

# %%
aplicacion.app.run(jupyter_mode="inline", port=8052, debug=False)
