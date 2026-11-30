"""Sección 2: EDA. Filtros globales (departamento, estaciones, fechas y variable) que actualizan todos los gráficos."""
import dash
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
from dash import Input, Output, callback, dcc, html

from dashboard import plots
from dashboard.data import VARIABLES, acf, estaciones, panel

dash.register_page(__name__, path="/eda", name="EDA", title="EDA · Viento a 24 h")

POR_DEFECTO = ["0029045000", "1301500070"]


def insight(texto):
    return html.Div(texto, className="insight")


def layout():
    est = estaciones()
    deptos = sorted(est.depto.dropna().str.title().unique())
    opciones = [{"label": r.etiqueta, "value": k} for k, r in est.sort_values("etiqueta").iterrows()]
    defecto = list(dict.fromkeys([e for e in POR_DEFECTO[:1] if e in est.index] + [est.media.idxmax()]))
    return html.Div([
        html.H2("Análisis exploratorio"),
        html.P("Los filtros de esta barra actualizan todos los gráficos de la página.", className="text-muted"),
        dbc.Card(dbc.CardBody(dbc.Row([
            dbc.Col([dbc.Label("Departamento"), dcc.Dropdown(deptos, None, id="eda-depto", placeholder="Todos", clearable=True)], md=3),
            dbc.Col([dbc.Label("Estaciones"), dcc.Dropdown(opciones, defecto, id="eda-est", multi=True)], md=5),
            dbc.Col([dbc.Label("Variable"), dcc.Dropdown([{"label": v, "value": k} for k, v in VARIABLES.items()], "vel",
                                                         id="eda-var", clearable=False)], md=2),
            dbc.Col([dbc.Label("Años"), dcc.RangeSlider(2020, 2025, 1, value=[2020, 2025], id="eda-anios",
                                                        marks={a: str(a) for a in range(2020, 2026)})], md=2),
            dbc.Col([dbc.Label("Rango de fechas (opcional)"),
                     dcc.DatePickerRange(id="eda-fechas", min_date_allowed="2020-01-01", max_date_allowed="2025-12-31",
                                         display_format="DD/MM/YYYY", clearable=True)], md=5, className="mt-2"),
        ])), className="mb-3 sticky-filtros"),
        dbc.Row([dbc.Col([dcc.Graph(id="eda-hist"), insight(
            "La distribución está cargada a la izquierda (vientos suaves) con una cola larga de vientos fuertes. Un modelo "
            "entrenado con error cuadrático aprende sobre todo la parte gruesa y se queda corto en la cola.")], md=6),
                 dbc.Col([dcc.Graph(id="eda-ciclo"), insight(
                     "El viento sube en la tarde y baja de madrugada (la brisa). Ese ciclo diario es la estructura que más usan "
                     "los modelos; por eso la persistencia es una referencia exigente.")], md=6)]),
        dbc.Row([dbc.Col([dcc.Graph(id="eda-acf"), insight(
            "Picos cada 24 h que siguen altos hasta 7 días: la misma hora de los días anteriores es informativa. Por eso la "
            "ventana de entrada es de 168 h. En el E1, ADF y KPSS no mostraron raíz unitaria, así que la serie no se diferencia.")], md=6),
                 dbc.Col([dcc.Graph(id="eda-serie"), insight(
                     "Hay cambios de nivel y huecos entre años en varias estaciones; el modelo se entrena con ventanas completas "
                     "y se reentrena en cada trimestre de prueba.")], md=6)]),
        dbc.Row([dbc.Col([dcc.Graph(id="eda-cajas"), insight(
            "La distribución cambia entre años (cambio de distribución entre particiones): por eso se valida con el bloque "
            "más reciente antes de cada origen y no con un año fijo.")], md=6),
                 dbc.Col([dcc.Graph(id="eda-mapa"), insight(
                     "Los vientos más fuertes están en La Guajira y la costa; el interior es más calmado. Un solo modelo debe "
                     "servir para regímenes muy distintos.")], md=6)]),
        dbc.Row([dbc.Col([dcc.Graph(id="eda-faltantes"), insight(
            "Calidad: la cobertura cambia mucho entre estaciones y años. No hay horas duplicadas (la serie se lleva a una "
            "rejilla horaria única); una estación con 99.8 % de ceros (anemómetro bloqueado) se excluyó.")], md=12)]),
        html.H4("Explorador"),
        dbc.Row([dbc.Col([dbc.Label("Eje x"), dcc.Dropdown([{"label": v, "value": k} for k, v in {**VARIABLES, "hora": "Hora del día"}.items()],
                                                            "temp", id="eda-x", clearable=False)], md=3),
                 dbc.Col([dbc.Label("Eje y"), dcc.Dropdown([{"label": v, "value": k} for k, v in {**VARIABLES, "hora": "Hora del día"}.items()],
                                                            "vel", id="eda-y", clearable=False)], md=3)]),
        dcc.Graph(id="eda-explorador"),
        insight("Con temperatura y velocidad se ve la brisa: las horas más cálidas tienden a tener más viento."),
    ])


def filtrar(estacs, depto, anios, desde, hasta):
    df = panel()
    est = estaciones()
    if depto:
        sel = est.index[est.depto.str.title() == depto]
        estacs = [e for e in (estacs or []) if e in sel] or list(sel)
    if not estacs:
        return df.iloc[0:0], []
    d = df[df.estacion.isin(estacs)]
    d = d[(d.tiempo.dt.year >= anios[0]) & (d.tiempo.dt.year <= anios[1])]
    if desde:
        d = d[d.tiempo >= pd.Timestamp(desde)]
    if hasta:
        d = d[d.tiempo <= pd.Timestamp(hasta) + pd.Timedelta(hours=23)]
    return d, estacs


@callback(Output("eda-hist", "figure"), Output("eda-ciclo", "figure"), Output("eda-acf", "figure"),
          Output("eda-serie", "figure"), Output("eda-cajas", "figure"), Output("eda-mapa", "figure"),
          Output("eda-faltantes", "figure"),
          Input("eda-est", "value"), Input("eda-depto", "value"), Input("eda-var", "value"), Input("eda-anios", "value"),
          Input("eda-fechas", "start_date"), Input("eda-fechas", "end_date"))
def actualizar(estacs, depto, var, anios, desde, hasta):
    d, estacs = filtrar(estacs, depto, anios, desde, hasta)
    eje = VARIABLES[var]
    est = estaciones()
    etiq = est.etiqueta.to_dict()
    if d.empty:
        vac = plots.vacia("Elija al menos una estación con datos en el periodo")
        return vac, vac, vac, vac, vac, plots.mapa(est.dropna(subset=["lat", "lon"]), "media"), vac
    hist = plots.histograma(d[var], f"Distribución de {eje.lower()} (asimetría {d[var].skew():+.2f})", eje)
    primera = estacs[0]
    s = d[d.estacion == primera].set_index("tiempo")[var].sort_index()
    s = s[~s.index.duplicated()].asfreq("h")
    fa = plots.acf_barras(acf(s.to_numpy()), f"Autocorrelación hasta 168 h: {etiq.get(primera, primera)}")
    serie = plots.series(d[d.estacion.isin(estacs[:6])], var, eje, etiq)
    sel = est.loc[[e for e in est.index if e in set(d.estacion)]] if depto or estacs else est
    mapa = plots.mapa(est.dropna(subset=["lat", "lon"]), "media")
    tabla = (d.assign(anio=d.tiempo.dt.year).groupby(["estacion", "anio"]).vel.count() / (365.25 * 24) * 100).unstack().clip(upper=100)
    tabla.index = [etiq.get(e, e) for e in tabla.index]
    return (hist, plots.ciclo_diario(d, var, eje), fa, serie, plots.cajas_por_anio(d, var, eje), mapa,
            plots.calor_faltantes(tabla.round(1)))


@callback(Output("eda-explorador", "figure"), Input("eda-est", "value"), Input("eda-depto", "value"),
          Input("eda-anios", "value"), Input("eda-x", "value"), Input("eda-y", "value"))
def explorar(estacs, depto, anios, x, y):
    d, _ = filtrar(estacs, depto, anios, None, None)
    d = d.assign(hora=d.tiempo.dt.hour)
    nombres = {**VARIABLES, "hora": "Hora del día"}
    return plots.dispersion_vars(d, x, y, nombres[x], nombres[y])
