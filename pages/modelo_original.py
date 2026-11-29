"""Subsección del modelo original: procedencia, descripción, pseudocódigo, diferencias, curvas, pruebas de hipótesis,
robustez, veredicto y ficha del modelo."""
import dash
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from dash import dcc, html

from dashboard import plots
from dashboard.data import RAIZ, leer_json, nombre

dash.register_page(__name__, path="/modelo-original", name="Modelo original", title="PADRE-TCN · Viento a 24 h")

ECUACIONES = r"""
**Mecanismo.** Para la ventana de hoy $q$ y las anclas $a_1,\dots,a_6$ (la misma hora de los seis días anteriores,
dentro de la misma ventana de 168 h), con un codificador TCN compartido:

$$\hat y_j = y_j + D(q, a_j), \qquad D(a,b) = g(a,b) - g(b,a)$$

$$\hat y = \sum_j w_j\,\hat y_j, \quad w = \mathrm{softmax}(\text{similitud}(q, a_j)), \qquad
s = \sqrt{\textstyle\sum_j w_j(\hat y_j-\hat y)^2}$$

**Proposición 1 (antisimetría).** $D(b,a) = g(b,a) - g(a,b) = -[g(a,b) - g(b,a)] = -D(a,b)$, para cualquier $g$ y
cualesquiera parámetros; en el modelo entrenado se cumple con error exactamente 0.

**Proposición 2.** Como $w_j > 0$ y $\sum_j w_j = 1$, $\min_j \hat y_j \le \hat y \le \max_j \hat y_j$: el pronóstico no
puede salir del rango que proponen las anclas (y por eso no corrige los vientos fuertes).
"""

PSEUDO = """Entrada: ventana x (168 h × 4 variables), parámetros θ
1. h_q ← TCN_θ(x)                      # representación de la hora de emisión
2. para j = 1..6: h_j ← TCN_θ(x hasta la hora τ − 24j)   # anclas, mismo codificador
3.   d_j ← g(h_q, h_j) − g(h_j, h_q)    # diferencia antisimétrica
4.   ŷ_j ← y(τ − 24j + 24) + d_j        # pronóstico desde el ancla j
5. w ← softmax(similitud(h_q, h_1..6))
6. ŷ ← Σ w_j ŷ_j ;  s ← sqrt(Σ w_j (ŷ_j − ŷ)²)
Salida: pronóstico ŷ e incertidumbre s (escala el intervalo conformal)"""


def tabla_contrastes(registros, metrica):
    filas = sorted(registros, key=lambda r: r["diferencia"])
    return dbc.Table([html.Thead(html.Tr([html.Th("Rival"), html.Th(f"Δ {metrica} (PADRE − rival)"),
                                          html.Th("p máx. (Holm)"), html.Th("Efecto (Cliff)"), html.Th("Decisión")])),
                      html.Tbody([html.Tr([html.Td(nombre(r["rival"])), html.Td(f"{r['diferencia']:+.4f}"),
                                           html.Td("< 0.001" if r["p_max_holm"] < 0.001 else f"{r['p_max_holm']:.3f}"),
                                           html.Td(r["efecto_cliff"]),
                                           html.Td("significativa" if r["rechaza_las_tres"] else "no significativa")])
                                  for r in filas])], size="sm", bordered=True, striped=True)


def figura_curva():
    c = leer_json("robustez.json")["curva_muestra"]
    f = go.Figure()
    for m, col in [("PADRE", plots.NARANJA), ("TCN", plots.VERDE)]:
        pts = sorted([r for r in c if r["modelo"] == m], key=lambda r: r["fraccion"])
        f.add_trace(go.Scatter(x=[100 * r["fraccion"] for r in pts], y=[r["mean"] for r in pts],
                               error_y=dict(array=[r["std"] for r in pts]), mode="lines+markers", name=nombre(m),
                               line=dict(color=col)))
    f.update_layout(template=plots.PLANTILLA, title="Curva de aprendizaje: RMSE con menos datos (último trimestre, 3 semillas)",
                    xaxis_title="Porcentaje de las ventanas de entrenamiento", yaxis_title="RMSE (m/s)", height=360,
                    legend=dict(orientation="h", y=-0.3))
    return f


def figura_perturbaciones():
    p = leer_json("robustez.json")["perturbaciones"]
    f = go.Figure()
    for tipo, col in [("ruido", plots.VERDE), ("faltantes", plots.NARANJA), ("quiebre", plots.TINTA)]:
        pts = [r for r in p if r["tipo"] == tipo]
        if not pts:
            continue
        niveles = sorted({r["nivel"] for r in pts})
        f.add_trace(go.Scatter(x=niveles, y=[sum(r["rmse"] for r in pts if r["nivel"] == n) / sum(1 for r in pts if r["nivel"] == n)
                                             for n in niveles], mode="lines+markers", name=tipo, line=dict(color=col)))
    f.update_layout(template=plots.PLANTILLA, title="Robustez ante perturbaciones de la entrada (PADRE-TCN)",
                    xaxis_title="Severidad", yaxis_title="RMSE (m/s)", height=360, legend=dict(orientation="h", y=-0.3))
    return f


def layout():
    c = leer_json("contrastes.json")
    ficha = (RAIZ / "MODEL_CARD.md").read_text(encoding="utf-8")
    abl = sorted(c["ablacion"], key=lambda r: r["componente"])
    return html.Div([
        html.H2("Modelo original: PADRE-TCN"),
        dbc.Alert([html.B("Veredicto: no superioridad en RMSE; mejores intervalos de la familia. "),
                   "PADRE-TCN no supera a los 12 rivales por más de δ = 0.02 m/s (el Transformer es mejor por 0.005 m/s, "
                   "con efecto despreciable). Sí cumple el hallazgo alternativo registrado antes de correr: es equivalente a "
                   "la TCN en RMSE (TOST) y tiene el menor Winkler de la familia en los 12 contrastes. No supera a los "
                   "benchmarks con viento fuerte ni en los conjuntos adicionales (4.º de 11 en ETTh1, 10.º en SDWPF, 8.º en NOAA)."],
                  color="info"),
        dbc.Row([
            dbc.Col(dbc.Card(dbc.CardBody([html.H5("Procedencia del mecanismo"), html.P(
                "Transferido y adaptado de PADRE (regresión por diferencias entre pares, Tynes et al., 2021), de las redes "
                "gemelas de regresión TNNR (Wetzel et al., 2022) y del ensamble de análogos (Delle Monache et al., 2013). "
                "Modificaciones propias: anclas causales dentro de la ventana, un solo codificador TCN, antisimetría exacta "
                "por construcción, pesos aprendidos por similitud y la dispersión entre anclas como incertidumbre."),
                html.P("Diferencia con el paper guía (DLinear): DLinear descompone la serie y ajusta capas lineales; PADRE-TCN "
                       "predice correcciones respecto de días análogos y entrega su propia medida de incertidumbre.",
                       className="small")])), md=6),
            dbc.Col(dbc.Card(dbc.CardBody([dcc.Markdown(ECUACIONES, mathjax=True)])), md=6),
        ], className="g-3 mb-3"),
        html.H5("Pseudocódigo"),
        html.Pre(PSEUDO, style={"background": "white", "padding": "0.8rem", "border": "1px solid #D5CFC2"}),
        html.H4("Pruebas de hipótesis (familia de 12 rivales, Holm, 3 pruebas por contraste)"),
        dbc.Tabs([dbc.Tab(tabla_contrastes(c["h1"], "RMSE"), label="H1: RMSE"),
                  dbc.Tab(tabla_contrastes(c["h2a"], "Winkler"), label="H2a: Winkler"),
                  dbc.Tab(dbc.Table([html.Thead(html.Tr([html.Th("Componente quitado"), html.Th("Métrica"),
                                                         html.Th("Δ (V6 − variante)"), html.Th("p máx. (Holm)")])),
                                     html.Tbody([html.Tr([html.Td(r["componente"]), html.Td(r["metrica"]),
                                                          html.Td(f"{r['diferencia']:+.4f}"),
                                                          html.Td("< 0.001" if r["p_max_holm"] < 0.001 else f"{r['p_max_holm']:.3f}")])
                                                 for r in abl])], size="sm", bordered=True), label="Ablación")]),
        dbc.Row([dbc.Col(dcc.Graph(figure=figura_curva()), md=6), dbc.Col(dcc.Graph(figure=figura_perturbaciones()), md=6)]),
        html.Div("Con solo el 10 % de los datos, el RMSE sube 0.0035 m/s: el modelo es robusto a la muestra. Es más sensible "
                 "que los benchmarks al ruido fuerte en la entrada.", className="insight"),
        html.H4("Ficha del modelo"),
        dbc.Card(dbc.CardBody(dcc.Markdown(ficha))),
    ])
