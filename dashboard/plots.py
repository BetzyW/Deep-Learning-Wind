"""Funciones que construyen las figuras del dashboard, con una plantilla y una paleta comunes (cinco colores)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

TINTA, VERDE, NARANJA, GRIS, FONDO = "#14232E", "#1F7A80", "#C2571A", "#9FB3BE", "#F6F4EF"
pio.templates["viento"] = go.layout.Template(layout=dict(
    font=dict(family="Segoe UI, Arial, sans-serif", size=14, color=TINTA),
    paper_bgcolor="white", plot_bgcolor="white", colorway=[VERDE, NARANJA, TINTA, GRIS],
    xaxis=dict(gridcolor="#E6E2DA", zeroline=False, linecolor=GRIS), yaxis=dict(gridcolor="#E6E2DA", zeroline=False, linecolor=GRIS),
    margin=dict(l=60, r=20, t=60, b=50), hoverlabel=dict(bgcolor="white"), title=dict(font=dict(size=16))))
PLANTILLA = "viento"


def vacia(texto="Sin datos para la selección"):
    f = go.Figure()
    f.add_annotation(text=texto, showarrow=False, font=dict(size=15, color=GRIS))
    f.update_layout(template=PLANTILLA, xaxis_visible=False, yaxis_visible=False, height=320)
    return f


def histograma(v, titulo, eje):
    v = pd.Series(v).dropna()
    if v.empty:
        return vacia()
    m, sd = v.mean(), v.std()
    f = go.Figure(go.Histogram(x=v, nbinsx=60, marker_color=GRIS, name="horas",
                               hovertemplate=f"{eje}: %{{x}}<br>horas: %{{y}}<extra></extra>"))
    f.add_vline(x=m, line=dict(color=TINTA, width=2), annotation_text=f"media {m:.2f}")
    f.add_vline(x=v.median(), line=dict(color=TINTA, dash="dot"), annotation_text=f"mediana {v.median():.2f}",
                annotation_position="bottom right")
    f.add_vrect(x0=m - sd, x1=m + sd, fillcolor=VERDE, opacity=0.10, line_width=0)
    f.update_layout(template=PLANTILLA, title=titulo, xaxis_title=eje, yaxis_title="Número de horas", showlegend=False,
                    height=360)
    return f


def series(df, var, eje, etiquetas):
    if df.empty:
        return vacia()
    f = go.Figure()
    for est, g in df.groupby("estacion"):
        d = g.set_index("tiempo")[var].resample("D").mean()
        f.add_trace(go.Scatter(x=d.index, y=d.values, mode="lines", name=etiquetas.get(est, est), line=dict(width=1.3),
                               hovertemplate="%{x|%d-%b-%Y}<br>%{y:.2f}<extra>%{fullData.name}</extra>"))
    f.update_layout(template=PLANTILLA, title="Serie diaria (media de cada día)", xaxis_title="Fecha", yaxis_title=eje,
                    height=360, legend=dict(orientation="h", y=-0.25))
    return f


def ciclo_diario(df, var, eje):
    if df.empty:
        return vacia()
    g = df.assign(hora=df.tiempo.dt.hour).groupby("hora")[var]
    q1, med, q3 = g.quantile(0.25), g.median(), g.quantile(0.75)
    f = go.Figure([go.Scatter(x=list(range(24)) + list(range(23, -1, -1)), y=list(q3) + list(q1[::-1]), fill="toself",
                              fillcolor="rgba(159,179,190,0.35)", line=dict(width=0), name="rango intercuartil",
                              hoverinfo="skip"),
                   go.Scatter(x=list(range(24)), y=med, mode="lines+markers", line=dict(color=TINTA, width=3),
                              name="mediana", hovertemplate="%{x} h: %{y:.2f}<extra></extra>")])
    f.update_layout(template=PLANTILLA, title="Ciclo diario", xaxis_title="Hora del día (local)", yaxis_title=eje,
                    height=360, legend=dict(orientation="h", y=-0.25))
    return f


def acf_barras(valores, titulo):
    if valores is None or np.all(np.isnan(valores)):
        return vacia()
    k = np.arange(1, len(valores) + 1)
    col = [NARANJA if x % 24 == 0 else GRIS for x in k]
    f = go.Figure(go.Bar(x=k, y=valores, marker_color=col, hovertemplate="rezago %{x} h: %{y:.2f}<extra></extra>"))
    f.add_hline(y=1.96 / np.sqrt(max(len(valores), 1) * 50), line=dict(color=GRIS, dash="dot"))
    f.update_layout(template=PLANTILLA, title=titulo, xaxis_title="Rezago (horas)", yaxis_title="Autocorrelación",
                    height=360)
    return f


def mapa(est, color):
    f = go.Figure(go.Scattermap(lat=est.lat, lon=est.lon, mode="markers",
                                marker=dict(size=10, color=est[color], colorscale=[[0, GRIS], [0.5, VERDE], [1, NARANJA]],
                                            colorbar=dict(title="m/s")),
                                text=est.etiqueta + "<br>media " + est.media.round(2).astype(str) + " m/s",
                                hoverinfo="text"))
    f.update_layout(template=PLANTILLA, map=dict(style="open-street-map", center=dict(lat=10.2, lon=-74.5), zoom=5.4),
                    height=420, margin=dict(l=0, r=0, t=40, b=0), title="Estaciones (color: velocidad media)")
    return f


def calor_faltantes(tabla):
    f = go.Figure(go.Heatmap(z=tabla.values, x=[str(c) for c in tabla.columns], y=tabla.index, zmin=0, zmax=100,
                             colorscale=[[0, NARANJA], [0.5, "#F3DCCB"], [1, VERDE]], colorbar=dict(title="% horas"),
                             hovertemplate="%{y}<br>%{x}: %{z:.0f} % de horas con dato<extra></extra>"))
    f.update_layout(template=PLANTILLA, title="Calidad: porcentaje de horas con dato por estación y año",
                    xaxis_title="Año", height=max(360, 18 * len(tabla) + 120), yaxis=dict(automargin=True))
    return f


def cajas_por_anio(df, var, eje):
    if df.empty:
        return vacia()
    f = go.Figure()
    for anio, g in df.groupby(df.tiempo.dt.year):
        f.add_trace(go.Box(y=g[var].sample(min(len(g), 20000), random_state=0), name=str(anio), marker_color=VERDE,
                           boxpoints=False))
    f.update_layout(template=PLANTILLA, title="Cambio de distribución entre años (particiones)", xaxis_title="Año",
                    yaxis_title=eje, showlegend=False, height=360)
    return f


def dispersion_vars(df, x, y, ex, ey):
    if df.empty:
        return vacia()
    d = df.sample(min(len(df), 6000), random_state=0)
    f = go.Figure(go.Scattergl(x=d[x], y=d[y], mode="markers", marker=dict(size=4, color=d.tiempo.dt.year, colorscale=[[0, GRIS], [1, VERDE]],
                                                                            colorbar=dict(title="Año"), opacity=0.6),
                               hovertemplate=f"{ex}: %{{x:.2f}}<br>{ey}: %{{y:.2f}}<extra></extra>"))
    f.update_layout(template=PLANTILLA, title=f"Explorador: {ey} frente a {ex} (muestra de 6 000 horas)", xaxis_title=ex,
                    yaxis_title=ey, height=380)
    return f


def pronostico(w, res, nombre_modelo):
    v = w.vel
    f = go.Figure(go.Scatter(x=v.index, y=v.values, mode="lines", line=dict(color=TINTA, width=1.6), name="velocidad medida",
                             hovertemplate="%{x|%d-%b %H:%M}: %{y:.2f} m/s<extra></extra>"))
    t = v.index[-1] + pd.Timedelta(hours=24)
    f.add_trace(go.Scatter(x=[t, t], y=[res["lo"], res["hi"]], mode="lines", line=dict(color=NARANJA, width=8),
                           opacity=0.35, name="intervalo al 90 %"))
    f.add_trace(go.Scatter(x=[t], y=[res["pred"]], mode="markers", marker=dict(color=NARANJA, size=14, symbol="diamond"),
                           name=f"pronóstico {nombre_modelo}", hovertemplate="pronóstico: %{y:.2f} m/s<extra></extra>"))
    if res.get("observado") is not None:
        f.add_trace(go.Scatter(x=[t], y=[res["observado"]], mode="markers",
                               marker=dict(color=TINTA, size=14, symbol="circle-open", line=dict(width=3)), name="observado",
                               hovertemplate="observado: %{y:.2f} m/s<extra></extra>"))
    f.add_vline(x=v.index[-1], line=dict(color=GRIS, dash="dot"))
    f.update_layout(template=PLANTILLA, title="Última semana y pronóstico a 24 h", xaxis_title="Hora", yaxis_title="m/s",
                    height=380, legend=dict(orientation="h", y=-0.25))
    return f


def importancia_horas(imp, titulo):
    k = np.arange(-len(imp) + 1, 1)
    col = [NARANJA if x % 24 == 0 else GRIS for x in k]
    f = go.Figure(go.Bar(x=k, y=imp, marker_color=col, hovertemplate="hora %{x}: %{y:.3f} m/s<extra></extra>"))
    f.update_layout(template=PLANTILLA, title=titulo, xaxis_title="Horas respecto de la emisión (0 = ahora; naranja = misma hora de días anteriores)",
                    yaxis_title="Cambio del pronóstico (m/s)", height=340)
    return f


def barras_simples(etiquetas, valores, titulo, eje, resaltar=None):
    col = [NARANJA if e == resaltar else VERDE for e in etiquetas]
    f = go.Figure(go.Bar(x=etiquetas, y=valores, marker_color=col, hovertemplate="%{x}: %{y:.3f}<extra></extra>"))
    f.update_layout(template=PLANTILLA, title=titulo, yaxis_title=eje, height=340)
    return f


def real_vs_pred(y, p, nombre_modelo):
    d = pd.DataFrame(dict(y=y, p=p)).dropna().sample(min(len(y), 8000), random_state=0)
    lim = [0, float(np.nanpercentile(np.r_[d.y, d.p], 99.5))]
    f = go.Figure(go.Scattergl(x=d.y, y=d.p, mode="markers", marker=dict(size=3, color=VERDE, opacity=0.35),
                               hovertemplate="observado %{x:.2f}<br>pronóstico %{y:.2f}<extra></extra>"))
    f.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(color=NARANJA, dash="dash"), name="y = x"))
    f.update_layout(template=PLANTILLA, title=f"Observado frente a pronóstico ({nombre_modelo}, muestra de 8 000)",
                    xaxis_title="Observado (m/s)", yaxis_title="Pronóstico (m/s)", showlegend=False, height=380)
    return f


def residuos(e, nombre_modelo):
    e = pd.Series(e).dropna()
    f = go.Figure(go.Histogram(x=e, nbinsx=80, marker_color=GRIS))
    f.add_vline(x=0, line=dict(color=TINTA))
    f.add_vline(x=e.mean(), line=dict(color=NARANJA, dash="dash"), annotation_text=f"media {e.mean():+.3f}")
    f.update_layout(template=PLANTILLA, title=f"Residuos (pronóstico − observado), DE {e.std():.2f} m/s",
                    xaxis_title="m/s", yaxis_title="Ventanas", height=380, xaxis_range=[-5, 5])
    return f


def pareto(df, x, y, ex, ey, titulo):
    d = df.dropna(subset=[x, y]).sort_values(x)
    frontera, mejor = [], np.inf
    for _, r in d.iterrows():
        if r[y] < mejor:
            frontera.append(r)
            mejor = r[y]
    fr = pd.DataFrame(frontera)
    f = go.Figure(go.Scatter(x=d[x], y=d[y], mode="markers+text", text=d.modelo, textposition="top center",
                             marker=dict(size=11, color=[NARANJA if m == "PADRE-TCN" else VERDE for m in d.modelo]),
                             hovertemplate="%{text}<br>" + ex + ": %{x:.3g}<br>" + ey + ": %{y:.3f}<extra></extra>"))
    f.add_trace(go.Scatter(x=fr[x], y=fr[y], mode="lines", line=dict(color=TINTA, dash="dot", shape="hv"),
                           name="frontera de Pareto"))
    f.update_layout(template=PLANTILLA, title=titulo, xaxis_title=ex, yaxis_title=ey, xaxis_type="log", height=420,
                    showlegend=False)
    return f
