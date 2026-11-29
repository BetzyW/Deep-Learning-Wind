"""Sección 3: Modelos. Tabla de líderes, predicción en vivo con intervalo y explicación local, diagnóstico,
calibración, interpretabilidad global, MCS y frontera de Pareto."""
import dash
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
from dash import Input, Output, State, callback, dash_table, dcc, html, no_update

from dashboard import explain, inference, plots
from dashboard.data import MODELOS_PRED, estaciones, leer_json, lideres, nombre, pred2025

dash.register_page(__name__, path="/modelos", name="Modelos", title="Modelos · Viento a 24 h")


def insight(texto):
    return html.Div(texto, className="insight")


def tabla_lideres():
    d = lideres().copy()
    d["RMSE (m/s)"] = d.apply(lambda r: f"{r.rmse_media:.4f} ± {r.rmse_de:.4f}", axis=1)
    cols = {"modelo": "Modelo", "grupo": "Grupo", "familia": "Familia", "RMSE (m/s)": "RMSE (m/s)", "mae": "MAE (m/s)",
            "winkler": "Winkler 90 %", "cobertura90": "Cobertura 90 %", "ece": "ECE", "parametros": "Parámetros",
            "mflops": "MFLOPs", "latencia_ms": "Latencia CPU (ms)", "memoria_mb": "Memoria GPU (MB)", "en_mcs": "En el MCS"}
    d = d[list(cols)].rename(columns=cols)
    for c, n in [("MAE (m/s)", 4), ("Winkler 90 %", 3), ("Cobertura 90 %", 3), ("ECE", 4), ("MFLOPs", 2),
                 ("Latencia CPU (ms)", 2), ("Memoria GPU (MB)", 0)]:
        d[c] = d[c].round(n)
    return dash_table.DataTable(
        d.to_dict("records"), [{"name": c, "id": c} for c in d.columns], sort_action="native", filter_action="native",
        page_size=15, style_table={"overflowX": "auto"},
        style_cell={"fontFamily": "Segoe UI, Arial", "fontSize": 13, "padding": "4px 8px", "textAlign": "left"},
        style_header={"backgroundColor": "#14232E", "color": "white", "fontWeight": 600},
        style_data_conditional=[{"if": {"filter_query": '{Modelo} = "PADRE-TCN"'}, "backgroundColor": "#F3DCCB"}])


def layout():
    est = estaciones()
    con_prueba = set(pred2025().estacion.unique())
    opciones = [{"label": r.etiqueta, "value": k} for k, r in est.sort_values("etiqueta").iterrows() if k in con_prueba]
    return html.Div([
        html.H2("Modelos"),
        html.H4("Tabla de líderes"),
        html.P("Prueba de 2025 (4 trimestres, 215 286 ventanas). RMSE como media ± desviación estándar entre las 10 semillas; "
               "Winkler, cobertura y ECE con intervalos conformales al 90 %; costo medido en el mismo equipo. Ordene o filtre "
               "con los encabezados.", className="text-muted"),
        tabla_lideres(),
        insight("Todos los modelos entrenados quedan en una franja de 0.011 m/s de RMSE: es el techo de desempeño con estas "
                "entradas. PADRE-TCN no gana en RMSE, pero tiene el menor Winkler (los mejores intervalos) de la familia."),
        html.Hr(),
        html.H4("Predicción en vivo"),
        dbc.Row([
            dbc.Col([dbc.Label("Estación"), dcc.Dropdown(opciones, "0029045000" if "0029045000" in con_prueba else opciones[0]["value"],
                                                         id="pred-est", clearable=False)], md=4),
            dbc.Col([dbc.Label("Fecha de emisión"), dcc.DatePickerSingle(id="pred-fecha", date="2025-11-14",
                                                                        min_date_allowed="2020-01-08", max_date_allowed="2025-12-30",
                                                                        display_format="DD/MM/YYYY")], md=3),
            dbc.Col([dbc.Label("Hora"), dcc.Dropdown([{"label": f"{h:02d}:00", "value": h} for h in range(24)], 15,
                                                     id="pred-hora", clearable=False)], md=2),
            dbc.Col([dbc.Label("Modelo"), dcc.Dropdown([{"label": nombre(m) + (" (en vivo, ONNX)" if m == "PADRE" else " (precalculado)"),
                                                         "value": m} for m in MODELOS_PRED], "PADRE", id="pred-modelo",
                                                       clearable=False)], md=3),
        ], className="g-2"),
        dbc.Button("Pronosticar", id="pred-boton", color="primary", className="mt-2"),
        html.Div(id="pred-avisos", className="mt-2"),
        dcc.Loading(dbc.Row([dbc.Col(html.Div(id="pred-resumen"), md=4), dbc.Col(dcc.Graph(id="pred-figura"), md=8)],
                            className="mt-2")),
        dcc.Loading(dcc.Graph(id="pred-explicacion")),
        html.Div(id="pred-explicacion-texto"),
        html.Hr(),
        html.H4("Diagnóstico del modelo"),
        dcc.Dropdown([{"label": nombre(m), "value": m} for m in MODELOS_PRED], "PADRE", id="diag-modelo", clearable=False,
                     style={"maxWidth": 320}),
        dcc.Loading(dbc.Row([dbc.Col(dcc.Graph(id="diag-real"), md=6), dbc.Col(dcc.Graph(id="diag-res"), md=6)])),
        dbc.Row([dbc.Col(dcc.Graph(id="diag-acf"), md=6), dbc.Col(dcc.Graph(id="diag-trim"), md=6)]),
        insight("Los residuos están centrados en cero y autocorrelacionados en el ciclo diario; con viento fuerte se corren a "
                "la izquierda (subestimación compartida por todos los modelos)."),
        html.Hr(),
        html.H4("Calibración e interpretabilidad"),
        dbc.Row([dbc.Col(dcc.Graph(figure=figura_calibracion()), md=6), dbc.Col(dcc.Graph(figure=figura_interpretabilidad()), md=6)]),
        insight("Con la recalibración conformal todos los modelos quedan calibrados en promedio (ECE ≤ 0.006). PADRE-TCN "
                "concentra más atribución en la misma hora de los días anteriores que el Transformer, como pide su diseño."),
        html.Hr(),
        html.H4("Comparación estadística y costo"),
        dbc.Row([dbc.Col(tabla_mcs(), md=5), dbc.Col(dcc.Graph(figure=figura_pareto()), md=7)]),
        insight("El Model Confidence Set al 90 % deja a PADRE-TCN dentro del grupo de los mejores modelos junto con otros 9; "
                "en latencia frente a calidad del intervalo, PADRE-TCN está en la frontera de Pareto."),
    ])


def figura_calibracion():
    d = lideres().dropna(subset=["ece"]).sort_values("ece")
    return plots.barras_simples(d.modelo, d.ece, "ECE después de la recalibración conformal (menor es mejor)", "ECE",
                                resaltar="PADRE-TCN")


def figura_interpretabilidad():
    import plotly.graph_objects as go
    i = leer_json("interpretabilidad.json")
    f = go.Figure()
    for m, col in [("PADRE", plots.NARANJA), ("Transformer", plots.VERDE)]:
        v = np.asarray(i[m]["importancia_hora"], dtype=float)
        v = v / v.sum()
        f.add_trace(go.Scatter(x=np.arange(-len(v) + 1, 1), y=v, mode="lines", name=nombre(m), line=dict(color=col)))
    f.update_layout(template=plots.PLANTILLA, title="Importancia global por hora (gradientes integrados, normalizada)",
                    xaxis_title="Horas respecto de la emisión", yaxis_title="Proporción de la atribución", height=340,
                    legend=dict(orientation="h", y=-0.3))
    return f


def tabla_mcs():
    m = leer_json("contrastes.json")["mcs"]
    filas = sorted(m["pvalores"].items(), key=lambda kv: -kv[1])
    return html.Div([html.H6("Model Confidence Set al 90 % (pérdida cuadrática horaria)"),
                     dbc.Table([html.Thead(html.Tr([html.Th("Modelo"), html.Th("p del MCS"), html.Th("¿Dentro?")])),
                                html.Tbody([html.Tr([html.Td(nombre(k)), html.Td(f"{v:.3f}"),
                                                     html.Td("sí" if k in m["incluidos"] else "no")]) for k, v in filas])],
                               size="sm", bordered=True, striped=True)])


def figura_pareto():
    d = lideres().dropna(subset=["latencia_ms", "winkler"])
    d = d[~d.clave.isin(["Chronos", "Moirai"])]
    return plots.pareto(d, "latencia_ms", "winkler", "Latencia en CPU por ventana (ms, escala log)", "Winkler al 90 % (m/s)",
                        "Frontera de Pareto: costo frente a calidad del intervalo")


@callback(Output("pred-resumen", "children"), Output("pred-figura", "figure"), Output("pred-explicacion", "figure"),
          Output("pred-explicacion-texto", "children"), Output("pred-avisos", "children"),
          Input("pred-boton", "n_clicks"), State("pred-est", "value"), State("pred-fecha", "date"), State("pred-hora", "value"),
          State("pred-modelo", "value"))
def pronosticar(n, est, fecha, hora, modelo):
    if not est or not fecha or hora is None:
        return no_update, no_update, no_update, no_update, dbc.Alert("Complete la estación, la fecha y la hora.", color="warning")
    emision = pd.Timestamp(fecha).normalize() + pd.Timedelta(hours=int(hora))
    try:
        if modelo == "PADRE":
            r = inference.predecir(est, emision)
            x = inference.escalar(r["ventana"])
            imp, _ = explain.por_hora(x, bloque=1)
            iv = explain.por_variable(x)
            expl = plots.importancia_horas(imp, "Explicación local: cuánto cambia el pronóstico al borrar cada hora")
            share = imp[[167 - 24 * k for k in range(7)]].sum() / max(imp.sum(), 1e-9)
            vars_txt = ", ".join(f"{n_}: {v:.3f}" for n_, v in zip(["velocidad", "dir. seno", "dir. coseno", "temperatura"], iv))
            texto = html.Div(f"La hora actual y la misma hora de los 6 días anteriores concentran el {share:.0%} del efecto. "
                             f"Cambio del pronóstico al borrar cada variable (m/s): {vars_txt}.", className="insight")
            fuente = f"en vivo con ONNX Runtime (latencia {r['latencia_ms']:.1f} ms)"
        else:
            p = pred2025()
            fila = p[(p.estacion == est) & (p.tiempo == emision)]
            if fila.empty:
                raise ValueError(f"{nombre(modelo)} no se exportó: solo hay pronósticos precalculados para las ventanas de "
                                 "prueba de 2025 de esa estación. Elija una fecha de 2025 con datos o use PADRE-TCN (en vivo).")
            fila = fila.iloc[0]
            w, y = inference.ventana(est, emision)
            lo, hi = inference.intervalo_precalculado(fila, modelo)
            r = dict(pred=float(fila[modelo]), lo=lo, hi=hi, observado=y, ventana=w, avisos=[])
            expl = plots.vacia("La explicación local en vivo está disponible para PADRE-TCN (ver la importancia global abajo)")
            texto = None
            fuente = "precalculado (media de 10 semillas, prueba de 2025)"
    except ValueError as e:
        return None, plots.vacia(), plots.vacia(), None, dbc.Alert(str(e), color="danger")
    resumen = dbc.Card(dbc.CardBody([
        html.H6(f"{nombre(modelo)} · {fuente}", className="text-muted"),
        html.Div(f"{r['pred']:.2f} m/s", className="cifra"),
        html.P(f"Intervalo de predicción al 90 %: {r['lo']:.2f} – {r['hi']:.2f} m/s (cobertura nominal 90 %; empírica en "
               f"2025: {lideres().set_index('clave').cobertura90.get(modelo, float('nan')):.1%})."),
        html.P(f"Observado 24 h después: {r['observado']:.2f} m/s" if r["observado"] is not None else "Sin observación 24 h después.")]))
    avisos = [dbc.Alert(a, color="warning", className="py-2") for a in r["avisos"]]
    return resumen, plots.pronostico(r["ventana"], r, nombre(modelo)), expl, texto, avisos


@callback(Output("diag-real", "figure"), Output("diag-res", "figure"), Output("diag-acf", "figure"),
          Output("diag-trim", "figure"), Input("diag-modelo", "value"))
def diagnostico(modelo):
    p = pred2025()
    e = p[modelo] - p.y
    serie = pd.Series(e.to_numpy(), index=p.tiempo).groupby(level=0).mean().sort_index().asfreq("h")
    from dashboard.data import acf
    f_acf = plots.acf_barras(acf(serie.to_numpy(), 72), "ACF de los residuos (media horaria entre estaciones)")
    rmse_t = p.assign(e2=e ** 2).groupby("origen").e2.mean() ** 0.5
    trim = plots.barras_simples([f"T{i + 1} ({o[:7]})" for i, o in enumerate(rmse_t.index)], rmse_t.values,
                                "RMSE por trimestre de prueba (error por origen)", "m/s")
    return plots.real_vs_pred(p.y, p[modelo], nombre(modelo)), plots.residuos(e, nombre(modelo)), f_acf, trim
