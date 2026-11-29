"""Dashboard del proyecto: pronóstico de la velocidad del viento a 24 h en el Caribe colombiano (Entregable 3).

Aplicación multipágina en Dash (use_pages=True): Contexto, EDA, Modelos y Modelo original. No entrena ni importa
PyTorch: lee los datos livianos de app_data/ y corre PADRE-TCN exportado a ONNX (artifacts/).
Local:   python app.py            →  http://127.0.0.1:8050
Render:  gunicorn app:server      (ver render.yaml)
"""
import dash
import dash_bootstrap_components as dbc
from dash import html

app = dash.Dash(__name__, use_pages=True, external_stylesheets=[dbc.themes.FLATLY], title="Viento a 24 h · Deep Learning",
                suppress_callback_exceptions=True)
server = app.server

navbar = dbc.NavbarSimple(
    children=[dbc.NavItem(dbc.NavLink("Contexto", href="/", active="exact")),
              dbc.NavItem(dbc.NavLink("EDA", href="/eda", active="exact")),
              dbc.NavItem(dbc.NavLink("Modelos", href="/modelos", active="exact")),
              dbc.NavItem(dbc.NavLink("Modelo original", href="/modelo-original", active="exact"))],
    brand="Pronóstico del viento a 24 h · Caribe colombiano", color="primary", dark=True, sticky="top")

pie = html.Footer(dbc.Container([
    html.Hr(),
    html.P(["Betzaida Ruiz · Deep Learning, Universidad del Norte · versión v3.0-e3 (29-nov-2026) · ",
            html.A("Libro", href="https://betzyw.github.io/Deep-Learning-Wind/", target="_blank"), " · ",
            html.A("Código", href="https://github.com/BetzyW/Deep-Learning-Wind", target="_blank"), " · ",
            html.A("DOI 10.5281/zenodo.24662925", href="https://doi.org/10.5281/zenodo.24662925", target="_blank")],
           className="small mb-1"),
    html.P("Datos: estaciones automáticas del IDEAM, Portal de Datos Abiertos de Colombia (CC BY-SA 4.0). "
           "Privacidad: la aplicación no registra ni guarda lo que el usuario selecciona; no usa cookies propias.",
           className="small text-muted")]), className="mt-4 mb-3")

app.layout = html.Div([navbar, dbc.Container(dash.page_container, fluid="lg", className="pt-3"), pie])

if __name__ == "__main__":
    app.run(debug=False)
