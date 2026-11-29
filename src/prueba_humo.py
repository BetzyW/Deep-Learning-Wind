"""Prueba de humo del dashboard desplegado (sección 10.1, paso 6 del enunciado del E3).

Visita cada página, lanza una predicción en vivo con PADRE-TCN y una precalculada con el Transformer a través del
mismo endpoint que usa el navegador, y verifica que las respuestas sean válidas y los tiempos aceptables.
Uso: python src/prueba_humo.py https://<servicio>.onrender.com      (por defecto, http://127.0.0.1:8050)
Salida: imprime el resultado y lo guarda en resultados/e3/prueba_humo.json.
"""
import json, sys, time
from pathlib import Path

import requests

URL = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8050").rstrip("/")
SALIDAS = ["pred-resumen.children", "pred-figura.figure", "pred-explicacion.figure", "pred-explicacion-texto.children",
           "pred-avisos.children"]


def pedir(metodo, ruta, **kw):
    t0 = time.perf_counter()
    r = requests.request(metodo, URL + ruta, timeout=120, **kw)
    return r, (time.perf_counter() - t0) * 1e3


def prediccion(modelo):
    cuerpo = {"output": ".." + "...".join(SALIDAS) + "..",
              "outputs": [{"id": s.split(".")[0], "property": s.split(".")[1]} for s in SALIDAS],
              "inputs": [{"id": "pred-boton", "property": "n_clicks", "value": 1}],
              "changedPropIds": ["pred-boton.n_clicks"],
              "state": [{"id": "pred-est", "property": "value", "value": "0029045000"},
                        {"id": "pred-fecha", "property": "date", "value": "2025-11-14"},
                        {"id": "pred-hora", "property": "value", "value": 15},
                        {"id": "pred-modelo", "property": "value", "value": modelo}]}
    return pedir("POST", "/_dash-update-component", json=cuerpo)


if __name__ == "__main__":
    filas, ok = [], True
    pedir("GET", "/")                                         # despierta el servicio (el plan gratuito se suspende)
    for ruta in ["/", "/eda", "/modelos", "/modelo-original", "/_dash-layout", "/_dash-dependencies"]:
        r, ms = pedir("GET", ruta)
        filas.append(dict(prueba=f"GET {ruta}", estado=r.status_code, ms=round(ms), ok=r.status_code == 200))
    for modelo in ["PADRE", "Transformer"]:
        r, ms = prediccion(modelo)
        valido = False
        if r.status_code == 200:
            texto = json.dumps(r.json(), ensure_ascii=False)
            valido = "m/s" in texto and "Intervalo de predicción al 90" in texto
        filas.append(dict(prueba=f"predicción {modelo}", estado=r.status_code, ms=round(ms), ok=valido and ms < 30000))
    ok = all(f["ok"] for f in filas)
    for f in filas:
        print(f"{'OK ' if f['ok'] else 'FALLA'}  {f['prueba']:<28} HTTP {f['estado']}  {f['ms']} ms")
    res = dict(url=URL, fecha=time.strftime("%Y-%m-%d %H:%M"), todo_ok=ok, pruebas=filas)
    Path("resultados/e3").mkdir(parents=True, exist_ok=True)
    Path("resultados/e3/prueba_humo.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    sys.exit(0 if ok else 1)
