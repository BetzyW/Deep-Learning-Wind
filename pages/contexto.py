"""Sección 1: Contexto. Problema, relevancia, preguntas e hipótesis, ficha de datos, metodología y limitaciones."""
import dash
import dash_bootstrap_components as dbc
from dash import html

from dashboard.data import estaciones, lideres

dash.register_page(__name__, path="/", name="Contexto", title="Contexto · Viento a 24 h")


def tarjeta(titulo, cuerpo, color="light"):
    return dbc.Card(dbc.CardBody([html.H5(titulo, className="card-title"), *cuerpo]), color=color, className="h-100")


def paso(n, texto):
    return dbc.Col(html.Div([html.Div(str(n), className="paso-num"), html.Div(texto, className="paso-txt")],
                            className="paso"), xs=6, md=3, lg=True)


def layout():
    est = estaciones()
    lid = lideres().set_index("clave")
    mejor = lid.loc["Transformer"]
    return html.Div([
        html.Div([
            html.H1("¿Qué viento habrá mañana a esta misma hora?", className="display-6"),
            html.P("Pronóstico de la velocidad media horaria del viento 24 horas adelante en las estaciones automáticas "
                   "del IDEAM del Caribe colombiano, usando solo la historia reciente de cada estación.", className="lead"),
            dbc.Row([
                dbc.Col(dbc.Card(dbc.CardBody([html.Div(f"{len(est)}", className="cifra"), html.Div("estaciones con datos (de 76 del panel)")])), md=3),
                dbc.Col(dbc.Card(dbc.CardBody([html.Div("1.3 M", className="cifra"), html.Div("mediciones horarias, 2020–2025")])), md=3),
                dbc.Col(dbc.Card(dbc.CardBody([html.Div(f"{mejor.rmse_media:.3f}", className="cifra"),
                                               html.Div("m/s: RMSE del mejor benchmark (Transformer) en 2025")])), md=3),
                dbc.Col(dbc.Card(dbc.CardBody([html.Div("13", className="cifra"), html.Div("modelos comparados con el modelo original")])), md=3),
            ], className="g-3 mb-4"),
        ]),
        dbc.Row([
            dbc.Col(tarjeta("Por qué importa", [
                html.P("La Guajira concentra el mayor potencial eólico del país. Allí opera desde 2004 Jepírachi, el primer "
                       "parque eólico de Colombia (19.5 MW, Empresas Públicas de Medellín), y el viento del día siguiente "
                       "condiciona la planeación de la generación, de los puertos y de los aeropuertos."),
                html.P("Fuente: Empresas Públicas de Medellín, Parque Eólico Jepírachi; IDEAM y UPME, Atlas de viento de "
                       "Colombia (2017).", className="small text-muted")]), md=6),
            dbc.Col(tarjeta("La referencia que hay que vencer", [
                html.P("La persistencia: «mañana a esta hora habrá el mismo viento que ahora». Como el viento del Caribe "
                       "sigue un ciclo diario muy marcado (la brisa), acierta bastante y es una vara exigente."),
                html.P(f"Persistencia: RMSE {lid.loc['Persistencia'].rmse_media:.3f} m/s en 2025.", className="small text-muted")]), md=6),
        ], className="g-3 mb-4"),
        html.H3("Preguntas de investigación e hipótesis"),
        dbc.Row([
            dbc.Col(tarjeta("Entregable 2: benchmark de 10 modelos", [html.Ul([
                html.Li("H1: algún modelo del Top 10 supera a Ridge por más de δ = 0.02 m/s. Se rechaza: la mayor ganancia es 0.0073 m/s."),
                html.Li("H2: el mejor preentrenado equivale al mejor entrenado desde cero. Se rechaza: Chronos es peor por 0.127 m/s."),
                html.Li("H3: la subestimación del viento fuerte va más allá del paper guía (DLinear). Se cumple: todos subestiman 1.15–1.28 m/s.")])]), md=6),
            dbc.Col(tarjeta("Entregable 3: modelo original PADRE-TCN", [
                html.P("Hipótesis del mecanismo: predecir cuánto cambia el viento respecto de la misma hora de los seis días "
                       "anteriores (anclas), con una diferencia antisimétrica por construcción, da un pronóstico tan bueno "
                       "como el de la TCN y una medida de incertidumbre propia (la discrepancia entre anclas)."),
                html.P("Mecanismo transferido y adaptado de la regresión por diferencias entre pares PADRE (Tynes et al., 2021, "
                       "química), de las redes gemelas de regresión TNNR (Wetzel et al., 2022, física) y del ensamble de "
                       "análogos (Delle Monache et al., 2013, meteorología).", className="small")]), md=6),
        ], className="g-3 mb-4"),
        html.H3("Ficha de los datos"),
        dbc.Table([html.Tbody([
            html.Tr([html.Th("Fuente"), html.Td("Estaciones automáticas del IDEAM, Portal de Datos Abiertos de Colombia (datos.gov.co)")]),
            html.Tr([html.Th("Periodo"), html.Td("Enero de 2020 a diciembre de 2025, una lectura por hora")]),
            html.Tr([html.Th("Licencia"), html.Td("CC BY-SA 4.0")]),
            html.Tr([html.Th("Observaciones"), html.Td("1 308 726 mediciones horarias de 76 estaciones en 7 departamentos; 686 491 ventanas válidas de 168 h")]),
            html.Tr([html.Th("Variables de entrada"), html.Td("Velocidad (m/s), dirección (seno y coseno) y temperatura (°C) de las últimas 168 h")]),
            html.Tr([html.Th("Variable objetivo"), html.Td("Velocidad media horaria 24 h después de la hora de emisión")]),
            html.Tr([html.Th("Tipo de problema"), html.Td("Pronóstico de series de tiempo (regresión) en un panel de estaciones; un modelo para todas")]),
            html.Tr([html.Th("Partición"), html.Td("Origen móvil trimestral: se entrena con todo lo anterior y se prueba en cada trimestre de 2025, con 24 h de embargo")]),
        ])], bordered=True, size="sm", className="mb-4"),
        html.H3("Metodología"),
        dbc.Row([paso(1, "EDA: ciclo diario, distribución y calidad"), paso(2, "Revisión sistemática: 1 998 registros → Top 10"),
                 paso(3, "Benchmark con el mismo presupuesto y origen móvil"), paso(4, "Pruebas de ajuste y sobreajuste"),
                 paso(5, "Comparación estadística: 3 pruebas, Holm, MCS"), paso(6, "Modelo original PADRE-TCN y su demostración"),
                 paso(7, "Evaluación ampliada: 3 conjuntos, robustez, calibración")], className="g-2 mb-4"),
        dbc.Row([
            dbc.Col(tarjeta("Limitaciones", [html.Ul([
                html.Li("Solo la historia de cada estación: sin pronósticos meteorológicos ni estaciones vecinas."),
                html.Li("El viento fuerte (≥ 6 m/s) es raro y todos los modelos lo subestiman."),
                html.Li("La red de estaciones cambia mucho entre años; varias estaciones tienen cambios de nivel.")])]), md=6),
            dbc.Col(tarjeta("Ética y sesgos", [
                html.P("Los datos son mediciones públicas sin información personal. El riesgo principal es de uso: un intervalo "
                       "bien calibrado en promedio puede dar falsa seguridad con viento extremo, donde la cobertura baja a 0.74. "
                       "No sustituye un pronóstico oficial."),
                html.P("Autora: Betzaida Ruiz (Deep Learning, Universidad del Norte). Colaboró: Yuryen Rollo. Desarrollado con "
                       "apoyo de Claude (Anthropic), declarado en el libro.", className="small text-muted")]), md=6),
        ], className="g-3"),
    ])
