"""
Laboratorio de Procesamiento Digital de Imágenes
Grupo 09 - Computación Visual - FISI-UNMSM - 2026

Ejecutar:
    pip install -r requirements.txt
    streamlit run app.py
"""
from pathlib import Path

import altair as alt
import cv2
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st

import procesamiento as pdi

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

st.set_page_config(page_title="Laboratorio PDI · Grupo 09", page_icon="🔬", layout="wide")

# ---------------------------------------------------------------------------
# Datos generales
# ---------------------------------------------------------------------------
CARPETA = Path(__file__).parent / "imagenes"
EJEMPLOS = {
    "Gato (color)": "gato.png",
    "Monedas": "monedas.png",
    "Luna": "luna.png",
    "Camarógrafo": "camarografo.png",
    "Documento escaneado": "documento.png",
    "Retinografía": "retina.jpg",
}

# Un registro por módulo: capítulo, título, idea clave e imagen sugerida
MODULOS = {
    "Inicio": None,
    "1. La imagen como matriz": dict(
        cap="Capítulo I", idea="Una imagen digital es una cuadrícula de números.",
        img="Gato (color)", portada="matriz"),
    "2. Histograma y contraste": dict(
        cap="Capítulo II", idea="El histograma muestra la exposición y permite corregir el contraste.",
        img="Luna", portada="histograma"),
    "3. Ruido y filtros": dict(
        cap="Capítulo III", idea="Filtrar es recalcular cada píxel a partir de sus vecinos.",
        img="Gato (color)", portada="filtro"),
    "4. Umbralización": dict(
        cap="Capítulo IV", idea="Umbralizar separa objeto y fondo en una imagen binaria.",
        img="Monedas", portada="otsu"),
    "5. Detección de bordes": dict(
        cap="Capítulo V", idea="Un borde es un cambio brusco de intensidad.",
        img="Camarógrafo", portada="canny"),
    "6. Casos de aplicación": dict(
        cap="Aplicación", idea="Las técnicas combinadas resuelven problemas reales.",
        img=None, portada="casos"),
}
NOMBRES = list(MODULOS)

AZUL, NARANJA, GRIS, ROJO = "#2563eb", "#f59e0b", "#94a3b8", "#dc2626"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#cbd5e1",
                     "axes.labelcolor": "#334155", "xtick.color": "#64748b",
                     "ytick.color": "#64748b"})

# ---------------------------------------------------------------------------
# Estilo visual
# ---------------------------------------------------------------------------
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1250px;}
[data-testid="stSidebar"] {border-right: 1px solid #e2e8f0;}
.hero {background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 60%, #3b82f6 100%);
       color: #fff; padding: 1.4rem 1.8rem; border-radius: 16px; margin-bottom: 1.2rem;}
.hero h1 {color: #fff; font-size: 1.9rem; margin: .25rem 0 .3rem 0; padding: 0;}
.hero p {color: #dbeafe; margin: 0; font-size: 1.02rem;}
.chip {display: inline-block; background: rgba(255,255,255,.18); color: #fff;
       padding: .15rem .7rem; border-radius: 999px; font-size: .78rem;
       letter-spacing: .04em; text-transform: uppercase;}
.chip-azul {display: inline-block; background: #dbeafe; color: #1e40af;
            padding: .1rem .6rem; border-radius: 999px; font-size: .75rem; font-weight: 600;}
.obs {background: #eff6ff; border-left: 4px solid #2563eb; border-radius: 8px;
      padding: .75rem 1rem; margin: .6rem 0 .4rem 0; color: #1e293b;}
.obs b {color: #1d4ed8;}
.res {background: #ecfdf5; border-left: 4px solid #10b981; border-radius: 8px;
      padding: .75rem 1rem; margin: .6rem 0; color: #064e3b;}
.paso {background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px;
       padding: .5rem .8rem; font-size: .88rem; color: #334155; min-height: 3.6rem;}
.paso b {color: #1d4ed8;}
[data-testid="stMetric"] {background: #f8fafc; border: 1px solid #e2e8f0;
       border-radius: 12px; padding: .6rem 1rem;}
[data-testid="stImageCaption"], .stImage figcaption {text-align: center; font-size: .85rem;}
.stTabs [data-baseweb="tab"] {font-size: 1rem; padding: .5rem 1rem;}
.stTabs [aria-selected="true"] {font-weight: 600;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Utilidades de presentación (las mismas en todos los módulos)
# ---------------------------------------------------------------------------
@st.cache_data
def cargar_ejemplo(nombre):
    return cv2.imread(str(CARPETA / EJEMPLOS[nombre]), cv2.IMREAD_COLOR)


def leer_subida(archivo, lado_max=900):
    """Lee la imagen subida y la reduce si es muy grande (para que responda rápido)."""
    datos = np.frombuffer(archivo.getvalue(), dtype=np.uint8)
    img = cv2.imdecode(datos, cv2.IMREAD_COLOR)
    if img is None or min(img.shape[:2]) < 32:
        return None
    if max(img.shape[:2]) > lado_max:
        f = lado_max / max(img.shape[:2])
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return img


def a_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img


def ver(img, titulo):
    st.image(a_rgb(img), caption=titulo, width="stretch")


def fila(imagenes):
    """Muestra imágenes en una fila: [(imagen, título), ...]."""
    for col, (img, tit) in zip(st.columns(len(imagenes)), imagenes):
        with col:
            ver(img, tit)


def encabezado(nombre):
    m = MODULOS[nombre]
    st.markdown(f'<div class="hero"><span class="chip">{m["cap"]}</span>'
                f'<h1>{nombre}</h1><p>{m["idea"]}</p></div>', unsafe_allow_html=True)


def observar(texto):
    st.markdown(f'<div class="obs"><b>Qué observar.</b> {texto}</div>', unsafe_allow_html=True)


def resultado(texto):
    st.markdown(f'<div class="res"><b>Resultado.</b> {texto}</div>', unsafe_allow_html=True)


def formula(latex, explicacion):
    with st.expander("Ver la fórmula"):
        st.latex(latex)
        st.caption(explicacion)


def metricas(datos):
    """Fila de indicadores: [(etiqueta, valor), ...]."""
    for col, (etq, val) in zip(st.columns(max(len(datos), 3)), datos):
        col.metric(etq, val)


def descargar(img, nombre):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        st.download_button("Descargar resultado (PNG)", buf.tobytes(),
                           file_name=nombre, mime="image/png")


def estilo_ejes(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#eef2f7", lw=.8)
    ax.set_axisbelow(True)


def grafico_histograma(series, umbral=None, acumulada=False, alto=2.5, titulo=None):
    """Histograma interactivo (zoom y valores al pasar el cursor).
    series = [(imagen_gris, etiqueta, color), ...]; alto en pulgadas (≈ 100 px cada una)."""
    filas, orden, colores = [], [], []
    for img, etiqueta, color in series:
        orden.append(etiqueta)
        colores.append(color)
        for n, (px, ac) in enumerate(zip(pdi.histograma(img), pdi.acumulado(img))):
            filas.append({"Nivel": n, "Píxeles": int(px),
                          "Acumulado": round(float(ac) * 100, 1), "Serie": etiqueta})
    df = pd.DataFrame(filas)
    color = alt.Color("Serie:N", scale=alt.Scale(domain=orden, range=colores),
                      legend=alt.Legend(orient="top", title=None))
    eje_x = alt.X("Nivel:Q", title="Nivel de gris (0 = negro · 255 = blanco)",
                  scale=alt.Scale(domain=[0, 255]))
    capas = [alt.Chart(df).mark_area(opacity=0.5, line={"width": 1.4}).encode(
        x=eje_x, y=alt.Y("Píxeles:Q", title="N.º de píxeles", stack=None), color=color,
        tooltip=[alt.Tooltip("Serie:N", title="Imagen"),
                 alt.Tooltip("Nivel:Q", title="Nivel de gris"),
                 alt.Tooltip("Píxeles:Q", title="Píxeles", format=","),
                 alt.Tooltip("Acumulado:Q", title="Acumulado (%)")])]
    if umbral is not None:
        df_u = pd.DataFrame({"Nivel": [int(umbral)], "Etiqueta": [f"Umbral T = {umbral}"]})
        capas.append(alt.Chart(df_u).mark_rule(color=ROJO, strokeWidth=2.5)
                     .encode(x="Nivel:Q", tooltip=["Etiqueta:N"]))
    grafico = alt.layer(*capas)
    if acumulada:
        linea = alt.Chart(df).mark_line(strokeDash=[5, 3], strokeWidth=2).encode(
            x=eje_x, color=alt.Color("Serie:N", scale=alt.Scale(domain=orden, range=colores),
                                     legend=None),
            y=alt.Y("Acumulado:Q", title="Acumulado (%) – –", scale=alt.Scale(domain=[0, 102]),
                    axis=alt.Axis(orient="right")))
        grafico = alt.layer(*capas, linea).resolve_scale(y="independent")
    grafico = grafico.properties(height=int(alto * 100))
    if titulo:
        grafico = grafico.properties(title=titulo)
    st.altair_chart(grafico.interactive(bind_y=False), width="stretch")


def tabla_matriz(m, fila0=0, col0=0):
    """Tabla de intensidades rotulada con las filas y columnas reales de la imagen."""
    df = pd.DataFrame(m, index=[f"fila {fila0 + i}" for i in range(m.shape[0])],
                      columns=[f"col {col0 + j}" for j in range(m.shape[1])])
    st.dataframe(df.style.background_gradient(cmap="gray", vmin=0, vmax=255)
                 .format("{:.0f}"), width="content")


def ir_a(nombre):
    st.session_state.modulo = nombre


def navegacion(nombre):
    """Botones «anterior / siguiente» al final de cada módulo."""
    st.divider()
    i = NOMBRES.index(nombre)
    c1, _, c3 = st.columns([1, 2, 1])
    if i > 1:
        c1.button(f"← {NOMBRES[i - 1]}", on_click=ir_a, args=(NOMBRES[i - 1],),
                  width="stretch")
    if i < len(NOMBRES) - 1:
        c3.button(f"{NOMBRES[i + 1]} →", on_click=ir_a, args=(NOMBRES[i + 1],),
                  type="primary", width="stretch")


def recorte(img, ancho=360, alto=240):
    """Recorta al centro y escala, para que todas las miniaturas midan lo mismo."""
    h, w = img.shape[:2]
    objetivo = ancho / alto
    if w / h > objetivo:
        nw = int(h * objetivo)
        img = img[:, (w - nw) // 2:(w - nw) // 2 + nw]
    else:
        nh = int(w / objetivo)
        img = img[(h - nh) // 2:(h - nh) // 2 + nh]
    return cv2.resize(img, (ancho, alto), interpolation=cv2.INTER_AREA)


@st.cache_data
def portada(tipo):
    """Miniatura que representa cada módulo en la página de inicio."""
    return recorte(_portada(tipo))


def _portada(tipo):
    if tipo == "matriz":
        g = pdi.a_gris(cargar_ejemplo("Gato (color)"))
        return pdi.reducir_resolucion(g, 12)[0]
    if tipo == "histograma":
        return pdi.ecualizar(pdi.a_gris(cargar_ejemplo("Luna")))
    if tipo == "filtro":
        g = pdi.a_gris(cargar_ejemplo("Gato (color)"))
        r = pdi.ruido_sal_pimienta(g, 8)
        mitad = g.shape[1] // 2
        return np.hstack([r[:, :mitad], pdi.filtrar(r, "Mediana", 5)[:, mitad:]])
    if tipo == "otsu":
        return pdi.umbral_otsu(pdi.a_gris(cargar_ejemplo("Monedas")), 5)[1]
    if tipo == "canny":
        g = pdi.a_gris(cargar_ejemplo("Camarógrafo"))
        return pdi.canny_por_pasos(g, 1.1, 40, 100)["final"]
    return pdi.contar_objetos(pdi.a_gris(cargar_ejemplo("Monedas")))["marcada"]


# ---------------------------------------------------------------------------
# Utilidades didácticas (módulos 4, 5 y 6)
# ---------------------------------------------------------------------------
VERDE = "#16a34a"

st.markdown("""
<style>
.idea {background: #f5f3ff; border: 1px solid #ddd6fe; border-radius: 12px;
       padding: .8rem 1.1rem; margin: .4rem 0 .8rem 0; color: #1e1b4b;}
.idea b {color: #5b21b6;}
</style>
""", unsafe_allow_html=True)


def coma(x, d=2):
    """Número con coma decimal, como en el informe."""
    return f"{x:.{d}f}".replace(".", ",")


def caso(problema, tecnicas, latex=None, nota=None):
    """Problema y técnica a la izquierda; fundamento (fórmula del informe) a la derecha."""
    if latex is None:
        st.markdown(f'<div class="idea"><b>Problema:</b> {problema}<br>'
                    f'<b>Técnica:</b> {tecnicas}</div>', unsafe_allow_html=True)
        return
    c1, c2 = st.columns([1, 1.1])
    with c1:
        st.markdown(f'<div class="idea"><b>Problema:</b> {problema}<br><br>'
                    f'<b>Técnica:</b> {tecnicas}</div>', unsafe_allow_html=True)
    with c2, st.container(border=True):
        st.markdown("**Fundamento**")
        st.latex(latex)
        if nota:
            st.caption(nota)


def idea(texto):
    st.markdown(f'<div class="idea"><b>Idea clave.</b> {texto}</div>', unsafe_allow_html=True)


def histograma_clases(img, t, incluye_t=True, otro=None, titulo=None, alto=2.6):
    """Histograma con las dos clases coloreadas: fondo (gris) y objeto (azul).
    incluye_t=True sigue la Ecuación IV-1 (f >= T); False sigue Otsu (C1 = niveles > t)."""
    h = pdi.histograma(img)
    niveles = np.arange(256)
    objeto = niveles >= t if incluye_t else niveles > t
    df = pd.DataFrame({"Nivel": niveles, "Píxeles": h.astype(int),
                       "Clase": np.where(objeto, "Objeto → 255", "Fondo → 0")})
    barras = alt.Chart(df).mark_bar(width=2.2).encode(
        x=alt.X("Nivel:Q", title="Nivel de gris", scale=alt.Scale(domain=[0, 255], nice=False)),
        y=alt.Y("Píxeles:Q", title="N.º de píxeles"),
        color=alt.Color("Clase:N", scale=alt.Scale(domain=["Fondo → 0", "Objeto → 255"],
                                                  range=[GRIS, AZUL]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Nivel:Q", "Píxeles:Q", "Clase:N"])
    capas = [barras, alt.Chart(pd.DataFrame({"x": [t]})).mark_rule(color=ROJO, strokeWidth=2.5)
             .encode(x="x:Q")]
    if otro is not None and otro != t:
        capas.append(alt.Chart(pd.DataFrame({"x": [otro]})).mark_rule(
            color=ROJO, strokeDash=[4, 3], strokeWidth=1.5).encode(x="x:Q"))
    graf = alt.layer(*capas).properties(height=int(alto * 100))
    if titulo:
        graf = graf.properties(title=titulo)
    st.altair_chart(graf, width="stretch")


def curva_otsu_prueba(curva, t_prueba, t_opt, alto=2.6):
    df = pd.DataFrame({"t": np.arange(256), "σ²B": curva})
    area = alt.Chart(df).mark_area(line={"color": AZUL, "width": 2}, color=AZUL, opacity=.12).encode(
        x=alt.X("t:Q", title="Umbral candidato t", scale=alt.Scale(domain=[0, 255], nice=False)),
        y=alt.Y("σ²B:Q", title="Varianza entre clases σ²B(t)"),
        tooltip=[alt.Tooltip("t:Q"), alt.Tooltip("σ²B:Q", format=".0f")])
    if t_prueba == t_opt:
        puntos = pd.DataFrame({"t": [t_opt], "σ²B": [curva[t_opt]],
                               "Punto": [f"Máximo: T* = {t_opt}"]})
    else:
        puntos = pd.DataFrame({"t": [t_opt, t_prueba], "σ²B": [curva[t_opt], curva[t_prueba]],
                               "Punto": [f"Máximo: T* = {t_opt}", f"Tu t = {t_prueba}"]})
    marcas = alt.Chart(puntos).mark_circle(size=140).encode(
        x="t:Q", y="σ²B:Q",
        color=alt.Color("Punto:N", scale=alt.Scale(range=[ROJO, NARANJA]),
                        legend=alt.Legend(orient="top", title=None)))
    regla = alt.Chart(pd.DataFrame({"t": [t_prueba]})).mark_rule(
        color=ROJO if t_prueba == t_opt else NARANJA, strokeDash=[4, 3]
                                                                ).encode(x="t:Q")
    st.altair_chart(alt.layer(area, regla, marcas).properties(
        height=int(alto * 100), title="Curva del criterio de Otsu"), width="stretch")


def grafico_lineas(x, series, titulo, eje_y, colores, marca=None, alto=2.2):
    df = pd.concat([pd.DataFrame({"x": x, "Valor": v, "Serie": n}) for n, v in series.items()])
    graf = alt.Chart(df).mark_line(strokeWidth=1.8).encode(
        x=alt.X("x:Q", title="Posición (píxel)",
                scale=alt.Scale(domain=[float(np.min(x)), float(np.max(x))], nice=False)),
        y=alt.Y("Valor:Q", title=eje_y, scale=alt.Scale(zero=False)),
        color=alt.Color("Serie:N", scale=alt.Scale(domain=list(series), range=colores),
                        legend=alt.Legend(orient="top", title=None) if len(series) > 1 else None))
    if marca is not None:
        graf = graf + alt.Chart(pd.DataFrame({"x": [marca]})).mark_rule(
            color="#94a3b8", strokeDash=[3, 3]).encode(x="x:Q")
    st.altair_chart(graf.properties(height=int(alto * 100), title=titulo), width="stretch")


# ---------------------------------------------------------------------------
# Barra lateral: solo dos decisiones (módulo e imagen)
# ---------------------------------------------------------------------------
if "modulo" not in st.session_state:
    st.session_state.modulo = "Inicio"

with st.sidebar:
    st.markdown("## 🔬 Laboratorio PDI")
    st.caption("Grupo 09 · Computación Visual · FISI-UNMSM")
    st.markdown("#### Paso 1 · Elige un módulo")
    modulo = st.radio("Módulo", NOMBRES, key="modulo", label_visibility="collapsed")

    imagen = None
    info = MODULOS[modulo]
    if info and info["img"]:
        st.markdown("#### Paso 2 · Elige una imagen")
        opciones = list(EJEMPLOS) + ["Subir mi propia imagen"]
        eleccion = st.selectbox("Imagen", opciones, key=f"img_{modulo}",
                                index=opciones.index(info["img"]),
                                label_visibility="collapsed")
        if eleccion == "Subir mi propia imagen":
            archivo = st.file_uploader("Imagen JPG o PNG", type=["jpg", "jpeg", "png"])
            if archivo is not None:
                imagen = leer_subida(archivo)
                if imagen is None:
                    st.error("No se pudo usar ese archivo. Prueba con otra imagen JPG o PNG "
                             "de al menos 32 × 32 píxeles.")
        else:
            imagen = cargar_ejemplo(eleccion)
        if imagen is not None:
            st.image(a_rgb(imagen), width="stretch")
        st.markdown("#### Paso 3 · Experimenta")
        st.caption("Mueve los controles de cada pestaña y compara el antes y el después.")

if info and info["img"] and imagen is None:
    encabezado(modulo)
    st.info("Sube una imagen JPG o PNG en el panel izquierdo para continuar.")
    st.stop()

gris = pdi.a_gris(imagen) if imagen is not None else None


# ---------------------------------------------------------------------------
# Inicio
# ---------------------------------------------------------------------------
if modulo == "Inicio":
    st.markdown(
        '<div class="hero"><span class="chip">Computación Visual · Grupo 09</span>'
        '<h1>Laboratorio de Procesamiento Digital de Imágenes</h1>'
        '<p>Un entorno de prueba para la teoría: cada módulo corresponde a un capítulo '
        'del informe y permite ver, modificar y medir lo que se explica.</p></div>',
        unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c1.markdown("**① Elige un módulo**  \nEn el panel izquierdo o en las tarjetas de abajo.")
    c2.markdown("**② Elige una imagen**  \nCada módulo ya trae una sugerida; también puedes subir la tuya.")
    c3.markdown("**③ Experimenta**  \nMueve los controles y lee el recuadro **«Qué observar»**.")
    st.write("")

    tarjetas = NOMBRES[1:]
    for inicio in (0, 3):
        cols = st.columns(3)
        for col, nombre in zip(cols, tarjetas[inicio:inicio + 3]):
            m = MODULOS[nombre]
            with col, st.container(border=True):
                st.markdown(f'<span class="chip-azul">{m["cap"]}</span>', unsafe_allow_html=True)
                st.image(a_rgb(portada(m["portada"])), width="stretch")
                st.markdown(f"**{nombre}**")
                st.caption(m["idea"])
                st.button("Abrir módulo", key=f"abrir_{nombre}", on_click=ir_a,
                          args=(nombre,), width="stretch")
    st.stop()


# ---------------------------------------------------------------------------
# Módulo 1. La imagen como matriz
# ---------------------------------------------------------------------------
if modulo == NOMBRES[1]:
    encabezado(modulo)
    alto, ancho = gris.shape
    es_color = imagen.ndim == 3 and not np.allclose(imagen[:, :, 0], imagen[:, :, 1])
    metricas([("Ancho × alto", f"{ancho} × {alto} px"),
              ("Total de píxeles", f"{ancho * alto:,}".replace(",", " ")),
              ("Canales", "3 (RGB)" if es_color else "1 (gris)"),
              ("Profundidad", "8 bits por canal")])
    t1, t2, t3 = st.tabs(["Canales RGB y gris", "Matriz de píxeles", "Resolución y bits"])

    with t1:
        if es_color:
            rojo, verde, azul = pdi.separar_canales(imagen)
            fila([(imagen, "Original (RGB)"), (rojo, "Canal rojo (R)"),
                  (verde, "Canal verde (G)"), (azul, "Canal azul (B)")])
            st.markdown("##### Conversión a escala de grises")
            fila([(imagen, "Color: 3 valores por píxel"), (gris, "Gris: 1 valor por píxel")])
            observar("cada canal guarda cuánta luz de ese color tiene cada píxel. "
                     "El gris combina los tres, con más peso para el verde.")
        else:
            ver(gris, "Esta imagen ya está en escala de grises")
            observar("elige «Gato (color)» en el panel izquierdo para ver la separación en canales.")
        formula(r"Y = 0.299\,R + 0.587\,G + 0.114\,B",
                "El verde pesa más porque el ojo humano es más sensible a él.")

    with t2:
        c1, c2 = st.columns(2)
        x = c1.slider("Columna (x)", 0, ancho - 5, ancho // 2)
        y = c2.slider("Fila (y)", 0, alto - 5, alto // 2)
        marcada = pdi.marcar_zona(gris, x, y, tam=5)
        zona = gris[y:y + 5, x:x + 5]
        c1, c2, c3 = st.columns([1.2, 1, 1.2])
        with c1:
            ver(marcada, f"La mira marca la zona de 5 × 5 en (x = {x}, y = {y})")
        with c2:
            ver(cv2.resize(zona, (250, 250), interpolation=cv2.INTER_NEAREST),
                "Zona de 5 × 5 ampliada")
        with c3:
            st.markdown("**Los mismos píxeles como números**")
            tabla_matriz(zona, fila0=y, col0=x)
            st.caption("0 = negro · 255 = blanco")
        observar("cada cuadro de la zona ampliada es un número de la tabla: "
                 "los cuadros más claros tienen valores más altos.")
        formula(r"f(x,y) \in \{0, 1, \dots, 255\}",
                "La imagen en gris es una función de la columna x y la fila y.")

    with t3:
        c1, c2 = st.columns(2)
        factor = c1.slider("Reducir la resolución (veces)", 1, 32, 8)
        bits = c2.slider("Profundidad de bits", 1, 8, 3)
        baja, forma = pdi.reducir_resolucion(gris, factor)
        cuant = pdi.reducir_bits(gris, bits)
        fila([(gris, f"Original · {ancho} × {alto} · 8 bits"),
              (baja, f"Resolución {forma[1]} × {forma[0]} píxeles"),
              (cuant, f"{bits} bits = {2 ** bits} niveles de gris")])
        observar("con menos píxeles se pierden detalles; con menos bits aparecen "
                 "franjas donde antes había degradados suaves.")
        formula(r"\text{niveles} = 2^{b} \qquad \text{tamaño} = M \times N \times b \text{ bits}",
                "b = bits por píxel; M × N = ancho × alto.")


# ---------------------------------------------------------------------------
# Módulo 2. Histograma y contraste
# ---------------------------------------------------------------------------
elif modulo == NOMBRES[2]:
    encabezado(modulo)
    t1, t2, t3 = st.tabs(["Brillo y contraste", "Ecualización", "Ecualización adaptativa (CLAHE)"])

    def rango(img):
        lo, hi = np.percentile(img, [1, 99])
        return f"{lo:.0f} – {hi:.0f}"

    with t1:
        c1, c2 = st.columns(2)
        alfa = c1.slider("Contraste (α)", 0.2, 3.0, 1.0, 0.1)
        beta = c2.slider("Brillo (β)", -100, 100, 0, 5)
        res = pdi.brillo_contraste(gris, alfa, beta)
        c1, c2 = st.columns([1, 1.2])
        with c1:
            fila([(gris, "Original"), (res, f"α = {alfa} · β = {beta}")])
        with c2:
            grafico_histograma([(gris, "Original", GRIS), (res, "Resultado", AZUL)])
        metricas([("Brillo medio", f"{gris.mean():.0f} → {res.mean():.0f}"),
                  ("Contraste (desv. estándar)", f"{gris.std():.0f} → {res.std():.0f}")])
        observar("β desplaza el histograma a la derecha (más claro) o a la izquierda "
                 "(más oscuro); α lo estira (más contraste) o lo encoge (menos contraste).")
        formula(r"g(x,y) = \alpha \cdot f(x,y) + \beta",
                "Los resultados fuera de 0-255 se recortan.")

    with t2:
        res = pdi.ecualizar(gris)
        c1, c2 = st.columns([1, 1.2])
        with c1:
            fila([(gris, "Original"), (res, "Ecualizada")])
        with c2:
            grafico_histograma([(gris, "Original", GRIS), (res, "Ecualizada", AZUL)],
                               acumulada=True, alto=2.7)
        metricas([("Rango de grises usado (1 %–99 %)", f"{rango(gris)} → {rango(res)}"),
                  ("Contraste (desv. estándar)", f"{gris.std():.0f} → {res.std():.0f}")])
        observar("el histograma ecualizado ocupa todo el rango 0-255 y su curva "
                 "acumulada (línea discontinua) se vuelve casi una recta.")
        formula(r"s_k = (L-1)\sum_{j=0}^{k} p(r_j)",
                "Cada nivel r_k se reemplaza por s_k usando el histograma acumulado. L = 256.")
        descargar(res, "ecualizada.png")

    with t3:
        c1, c2 = st.columns(2)
        limite = c1.slider("Límite de contraste", 1.0, 8.0, 2.0, 0.5)
        bloques = c2.slider("Bloques por lado", 2, 16, 8)
        glob = pdi.ecualizar(gris)
        loc = pdi.clahe(gris, limite, bloques)
        fila([(gris, "Original"), (glob, "Ecualización global"),
              (loc, f"CLAHE · {bloques} × {bloques} bloques")])
        observar("CLAHE ecualiza por zonas: realza los detalles locales sin "
                 "exagerar el ruido, como sí puede hacerlo la ecualización global.")


# ---------------------------------------------------------------------------
# Módulo 3. Ruido y filtros
# ---------------------------------------------------------------------------
elif modulo == NOMBRES[3]:
    encabezado(modulo)

    with st.container(border=True):
        st.markdown("**Primero, añade ruido a la imagen**")
        c1, c2 = st.columns(2)
        tipo_ruido = c1.radio("Tipo de ruido", ["Gaussiano", "Sal y pimienta"], horizontal=True)
        if tipo_ruido == "Gaussiano":
            nivel = c2.slider("Intensidad del ruido (σ)", 0, 60, 25)
            ruidosa = pdi.ruido_gaussiano(gris, nivel)
        else:
            nivel = c2.slider("Píxeles afectados (%)", 0, 30, 8)
            ruidosa = pdi.ruido_sal_pimienta(gris, nivel)

    t1, t2, t3 = st.tabs(["Aplicar un filtro", "Comparar los tres filtros",
                          "Convolución paso a paso"])

    with t1:
        c1, c2, c3 = st.columns(3)
        tipo = c1.radio("Filtro", ["Media", "Gaussiano", "Mediana"], horizontal=True)
        k = c2.slider("Tamaño de la ventana (k × k)", 3, 15, 5, 2)
        sigma = c3.slider("σ del gaussiano", 0.5, 6.0, 1.5, 0.5, disabled=tipo != "Gaussiano")
        filtrada = pdi.filtrar(ruidosa, tipo, k, sigma)
        e_ruido, e_filtro = pdi.ecm(ruidosa, gris), pdi.ecm(filtrada, gris)
        fila([(gris, "Original sin ruido"), (ruidosa, "Con ruido"),
              (filtrada, f"Filtro {tipo.lower()} {k} × {k}")])
        metricas([("ECM con ruido", f"{e_ruido:.0f}"),
                  ("ECM después del filtro", f"{e_filtro:.0f}"),
                  ("Reducción del error", f"{100 * (1 - e_filtro / e_ruido):.0f} %"
                   if e_ruido > 0 else "—")])
        observar("el ECM mide cuánto se aleja la imagen de la original (menor es mejor). "
                 "Con una ventana más grande se quita más ruido, pero se borran detalles.")
        if tipo == "Gaussiano":
            formula(r"G(x,y)=\frac{1}{2\pi\sigma^2}\,e^{-\frac{x^2+y^2}{2\sigma^2}}",
                    "Los vecinos cercanos pesan más que los lejanos; σ controla el ancho de la campana.")
        elif tipo == "Media":
            formula(r"g(x,y)=\frac{1}{k^2}\sum_{s}\sum_{t} f(x+s,\,y+t)",
                    "Cada píxel se reemplaza por el promedio de su ventana.")
        else:
            formula(r"g(x,y)=\operatorname{mediana}\{f(x+s,\,y+t)\}",
                    "Se ordenan los valores de la ventana y se toma el del centro: "
                    "los extremos se descartan.")
        descargar(filtrada, "filtrada.png")

    with t2:
        k = st.slider("Tamaño de la ventana para los tres filtros", 3, 15, 5, 2, key="k_comp")
        resultados = {t: pdi.filtrar(ruidosa, t, k, 1.5) for t in ["Media", "Gaussiano", "Mediana"]}
        errores = {t: pdi.ecm(img, gris) for t, img in resultados.items()}
        mejor = min(errores, key=errores.get)
        fila([(img, f"{t}{'  ★ mejor' if t == mejor else ''}") for t, img in resultados.items()])
        c1, c2 = st.columns([1.3, 1])
        with c1:
            fig, ax = plt.subplots(figsize=(6, 2.3))
            nombres = ["Sin filtrar"] + list(errores)
            valores = [pdi.ecm(ruidosa, gris)] + list(errores.values())
            colores = [GRIS] + [AZUL if t == mejor else "#93c5fd" for t in errores]
            barras = ax.barh(nombres, valores, color=colores)
            ax.bar_label(barras, fmt="%.0f", fontsize=8, padding=3)
            ax.invert_yaxis()
            estilo_ejes(ax, "Error cuadrático medio (menor es mejor)", "")
            ax.grid(False)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        with c2:
            resultado(f"con ruido <b>{tipo_ruido.lower()}</b>, el mejor filtro es "
                      f"<b>{mejor.lower()}</b> (ECM = {errores[mejor]:.0f}).")
            st.caption(f"Ventana {k} × {k}; el gaussiano usa σ = 1,5.")
        observar("cambia el tipo de ruido en el recuadro de arriba: con ruido gaussiano "
                 "gana el gaussiano; con sal y pimienta gana la mediana.")
        formula(r"\text{ECM}=\frac{1}{MN}\sum_{x=1}^{M}\sum_{y=1}^{N}\left[I(x,y)-\hat{I}(x,y)\right]^2",
                "Error promedio al cuadrado entre la imagen original I y la filtrada Î (menor es mejor).")

    with t3:
        st.write("Se toma una ventana real de 3 × 3 de la imagen con ruido y se calcula "
                 "el nuevo valor del píxel central.")
        alto, ancho = ruidosa.shape
        # Por defecto, el centro de la imagen (gato: columna 225, fila 150, como en el informe).
        if st.session_state.get("conv_dim") != (ancho, alto):
            st.session_state.conv_dim = (ancho, alto)
            st.session_state.conv_x, st.session_state.conv_y = ancho // 2, alto // 2

        def ir_a_ruidoso():
            st.session_state.conv_x, st.session_state.conv_y = pdi.buscar_pixel_ruidoso(gris, ruidosa)

        def ir_al_centro():
            st.session_state.conv_x, st.session_state.conv_y = ancho // 2, alto // 2

        c1, c2, c3 = st.columns(3)
        x = c1.slider("Columna", 1, ancho - 2, key="conv_x")
        y = c2.slider("Fila", 1, alto - 2, key="conv_y")
        tipo = c3.radio("Filtro", ["Media", "Gaussiano", "Mediana"], key="tipo_paso",
                        horizontal=True)
        b1, b2, _ = st.columns([1, 1, 2])
        b1.button("Buscar un píxel con ruido", on_click=ir_a_ruidoso, width="stretch")
        b2.button("Volver al centro", on_click=ir_al_centro, width="stretch")
        ventana = ruidosa[y - 1:y + 2, x - 1:x + 2]
        valor, detalle = pdi.convolucion_3x3(ventana, tipo)
        c0, c1, c2, c3 = st.columns([1.05, 1.1, 1.1, 0.95])
        with c0:
            ver(pdi.recorte_3x3(ruidosa, x, y), "Rojo: ventana 3 × 3 · amarillo: centro")
        with c1:
            st.markdown("**① Ventana (vecindario)**")
            tabla_matriz(ventana, fila0=y - 1, col0=x - 1)
        with c2:
            if tipo == "Mediana":
                st.markdown("**② Valores ordenados**")
                st.markdown(" · ".join(f"**:blue[{int(v)}]**" if i == 4 else str(int(v))
                                       for i, v in enumerate(detalle)))
                st.caption("Se toma el valor del centro (5.º de 9).")
            else:
                st.markdown("**② Kernel (pesos)**")
                st.dataframe(pd.DataFrame(np.round(detalle, 3)), width="content")
                st.caption("Media: todos pesan 1/9 · Gaussiano: 1/16 × [1 2 1; 2 4 2; 1 2 1]")
        with c3:
            st.markdown("**③ Resultado**")
            antes = int(ventana[1, 1])
            st.metric("Píxel central", valor, delta=f"{valor - antes:+d} (antes {antes})")
            st.caption(f"Original sin ruido: **{int(gris[y, x])}**")
        observar("cuando el píxel central es ruido, el filtro lo acerca al valor de sus vecinos.")


# ---------------------------------------------------------------------------
# Módulo 4. Umbralización  (Capítulo IV)
# ---------------------------------------------------------------------------
elif modulo == NOMBRES[4]:
    encabezado(modulo)
    t1, t2, t3 = st.tabs(["Separar objetos (umbral fijo)", "Que Otsu elija el umbral",
                          "Imagen con sombra (adaptativo)"])
    es_monedas = st.session_state.get(f"img_{modulo}", "Monedas") == "Monedas"

    with t1:
        caso("separar los objetos del fondo para poder contarlos.",
             "umbral global fijo: cada píxel se compara con un valor T elegido a mano.",
             r"g(x,y)=\begin{cases}255 & f(x,y)\ge T\\ 0 & f(x,y)<T\end{cases}",
             "Ecuación IV-1: el resultado es una máscara binaria.")
        t = st.slider("Umbral T", 0, 255, 60, key="t_fijo")
        mascara = pdi.umbral_fijo(pdi.suavizar_sigma(gris, 1.1), t)
        marcada, n_obj = pdi.marcar_objetos(gris, mascara)
        fila([(gris, "Original"), (mascara, f"Máscara con T = {t}"),
              (marcada, "Objetos encontrados")])
        metricas([("Objetos detectados", f"{n_obj}" + (" de 24" if es_monedas else "")),
                  ("Píxeles en blanco", f"{coma(pdi.porcentaje_blanco(mascara), 1)} %")])
        observar("con «Monedas»: con T = 60 el fondo se une a las monedas (9 objetos); hacia "
                 "T = 110 se separan las 24; con T = 150 las monedas se parten (27 objetos) y con "
                 "T = 180 solo quedan los reflejos (9 objetos).")

    with t2:
        caso("no adivinar T: que el algoritmo lo calcule para cada imagen.",
             "método de Otsu: prueba cada umbral t y elige el que maximiza la varianza entre clases.",
             r"\begin{gathered}\sigma_B^2(t)=\omega_0(t)\,\omega_1(t)\,[\mu_0(t)-\mu_1(t)]^2"
             r"\\[4pt] T^{*}=\arg\max_t\,\sigma_B^2(t)\end{gathered}",
             "ω: proporción de píxeles de cada clase · μ: gris medio de cada clase (Ec. IV-4 y IV-5).")
        t_opt, res_otsu, suave = pdi.umbral_otsu(gris, 5)
        marcada_o, n_o = pdi.marcar_objetos(gris, res_otsu)
        t_mano = st.session_state.get("t_fijo", 60)
        _, n_mano = pdi.marcar_objetos(gris, pdi.umbral_fijo(pdi.suavizar_sigma(gris, 1.1), t_mano))
        fila([(gris, "Original"), (res_otsu, f"Máscara de Otsu · T = {t_opt}"),
              (marcada_o, "Objetos encontrados")])
        c1, c2 = st.columns(2)
        with c1:
            histograma_clases(suave, t_opt, incluye_t=False,
                              titulo=f"El umbral cae en el valle del histograma (T = {t_opt})")
        with c2:
            curva_otsu_prueba(pdi.curva_otsu(suave), t_opt, t_opt)
        metricas([("Umbral elegido por Otsu", f"T = {t_opt}"),
                  ("Objetos con Otsu", f"{n_o}" + (" de 24" if es_monedas else "")),
                  ("Objetos con tu T de la pestaña anterior", f"{n_mano} (T = {t_mano})")])
        st.markdown("##### El mismo método en otras imágenes, sin tocar nada")
        otras = ["Luna", "Camarógrafo", "Retinografía"]
        res_otras = []
        for nombre in otras:
            g = pdi.a_gris(cargar_ejemplo(nombre))
            t_x, m_x, _ = pdi.umbral_otsu(g, 5)
            res_otras.append((m_x, f"{nombre} · Otsu eligió T = {t_x}"))
        fila(res_otras)
        observar("Otsu encuentra un umbral distinto para cada imagen, sin probar a mano. "
                 "Es útil cuando hay que procesar muchas imágenes parecidas.")

    with t3:
        doc = pdi.a_gris(cargar_ejemplo("Documento escaneado"))
        caso("binarizar una hoja con sombra para que el texto se lea en toda la página.",
             "umbralización adaptativa: cada píxel tiene su propio umbral, calculado con su vecindario.",
             r"T(x,y)=\mu(x,y)-C",
             "μ: media gaussiana del vecindario · C: constante (variante usada en la aplicación).")
        bloque = st.slider("Tamaño del vecindario (adaptativo)", 3, 75, 35, 2)
        t_doc, otsu_d, _ = pdi.umbral_otsu(doc, 1)
        adapt = pdi.umbral_adaptativo(doc, "Gaussiano", bloque, 10)
        fila([(doc, "Hoja con sombra"), (otsu_d, f"Un solo umbral (Otsu, T = {t_doc})"),
              (adapt, f"Adaptativo · vecindario {bloque} × {bloque}")])
        st.markdown("##### Zoom a la zona en sombra")
        zona = pdi.zona_sombra(doc)
        fila([(pdi.ampliar(doc[zona]), "Original"), (pdi.ampliar(otsu_d[zona]), "Otsu"),
              (pdi.ampliar(adapt[zona]), "Adaptativo")])
        observar("en la sombra, el umbral único deja todo negro y se pierden las letras; el "
                 "adaptativo las recupera. Con un vecindario muy pequeño (5) los trazos se "
                 "adelgazan y aparecen puntos sueltos.")


# ---------------------------------------------------------------------------
# Módulo 5. Detección de bordes  (Capítulo V)
# ---------------------------------------------------------------------------
elif modulo == NOMBRES[5]:
    encabezado(modulo)
    t0, t1, t2, t3 = st.tabs(["¿Cómo se encuentra un borde?", "Encontrar contornos",
                              "Sobel o Canny", "Bordes con ruido"])

    with t0:
        caso("entender qué «ve» un detector: dónde está un borde y por qué el ruido lo confunde.",
             "derivada de la intensidad: un borde es un pico de la derivada.",
             r"\frac{\partial I}{\partial x}\approx\frac{I(x+1)-I(x-1)}{2}",
             "Diferencia central (Ecuación 5.4). Derivar acentúa el ruido; por eso se suaviza antes.")
        c1, c2 = st.columns(2)
        ruido_p = c1.slider("Ruido añadido", 0, 30, 12, key="ruido_perfil")
        sig_p = c2.slider("Suavizado σ antes de derivar", 0.0, 6.0, 3.0, 0.5, key="sig_perfil")
        etiqueta_s = f"tras suavizar (σ = {coma(sig_p, 1)})" if sig_p > 0 else "(σ = 0: sin suavizar)"

        st.markdown("##### 1 · Un borde ideal en escalón (Figura 5.1)")
        x, ideal, con_ruido, d_cruda, d_suave = pdi.perfil_escalon(ruido_p, sig_p)
        c1, c2, c3 = st.columns(3)
        with c1:
            grafico_lineas(x, {"Sin ruido": ideal, "Con ruido": con_ruido},
                           "(a) Intensidad", "Intensidad", [GRIS, AZUL], alto=3.0)
        with c2:
            grafico_lineas(x, {"Derivada": d_cruda}, "(b) Derivada sin suavizar",
                           "Derivada", [ROJO], marca=100, alto=2.6)
        with c3:
            grafico_lineas(x, {"Derivada": d_suave}, f"(c) Derivada {etiqueta_s}",
                           "Derivada", [VERDE], marca=100, alto=2.6)
        metricas([("Picos fuertes sin suavizar", f"{pdi.picos_fuertes(d_cruda)}"),
                  ("Picos fuertes tras suavizar", f"{pdi.picos_fuertes(d_suave)}"),
                  ("Bordes reales", "1")])

        st.markdown("##### 2 · Una fila de la imagen real")
        alto_i, ancho_i = gris.shape
        y_f = st.slider("Fila a analizar", 0, alto_i - 1, alto_i // 2, key="fila_perfil")
        orig_f, ruid_f, d1_f, d2_f = pdi.perfil_fila(gris, y_f, ruido_p, sig_p)
        vista = pdi.ruido_gaussiano(gris, ruido_p) if ruido_p > 0 else gris.copy()
        vista = cv2.cvtColor(vista, cv2.COLOR_GRAY2BGR)
        cv2.line(vista, (0, y_f), (ancho_i - 1, y_f), (0, 0, 255), 2)
        pos = np.arange(ancho_i)
        c1, c2 = st.columns([1, 1.6])
        with c1:
            ver(vista, f"Fila y = {y_f} (línea roja)")
        with c2:
            grafico_lineas(pos, {"Sin ruido": orig_f, "Con ruido": ruid_f},
                           "Intensidad a lo largo de la fila", "Gris", [GRIS, AZUL], alto=2.6)
            grafico_lineas(pos, {"|Derivada|": np.abs(d1_f)}, "|Derivada| sin suavizar",
                           "|Derivada|", [ROJO], alto=1.8)
            grafico_lineas(pos, {"|Derivada|": np.abs(d2_f)}, f"|Derivada| {etiqueta_s}",
                           "|Derivada|", [VERDE], alto=1.8)
        observar("sin suavizar, el ruido produce muchos picos falsos en la derivada (rojo). Tras "
                 "suavizar (verde) quedan solo los picos de los bordes reales: en la fila, los "
                 "saltos entre el abrigo, el trípode y el césped. Es la idea que Canny aplica en 2D.")

    with t1:
        caso("marcar los contornos de los objetos de una escena.",
             "detector de Canny: suavizado, gradiente, supresión de no máximos y doble umbral "
             "con histéresis.",
             r"M=\sqrt{G_x^2+G_y^2}\qquad \theta=\operatorname{atan2}(G_y,G_x)",
             "Borde fuerte si M ≥ TH · débil si TL ≤ M < TH (se acepta solo si toca uno fuerte).")
        c1, c2, c3 = st.columns(3)
        sig = c1.slider("Suavizado σ", 0.5, 4.0, 1.1, 0.1)
        t_bajo = c2.slider("Umbral bajo", 0, 255, 40)
        t_alto = c3.slider("Umbral alto", 0, 255, 100)
        if t_bajo >= t_alto:
            st.warning("El umbral bajo debe ser menor que el alto.")
        cp = pdi.canny_por_pasos(gris, sig, t_bajo, t_alto)
        bordes = cp["final"]
        fila([(gris, "Original"), (pdi.superponer(gris, bordes), "Contornos sobre la imagen"),
              (bordes, "Solo los bordes")])
        metricas([("Píxeles de borde", f"{coma(pdi.porcentaje_bordes(bordes), 1)} %")])
        observar("sube σ: desaparece la textura del césped y quedan los contornos principales. "
                 "Sube el umbral alto: quedan solo los bordes más marcados.")
        with st.expander("Ver las cuatro etapas de Canny con estos parámetros"):
            fila([(cp["suave"], "1 · Suavizado gaussiano"),
                  (pdi.a_visible(cp["magnitud"]), "2 · Magnitud del gradiente"),
                  (pdi.a_visible(cp["delgado"]), "3 · Supresión de no máximos"),
                  (cp["colores"], "4 · Doble umbral (blanco fuerte · verde débil aceptado · naranja descartado)")])
        descargar(bordes, "contornos.png")

    with t2:
        caso("obtener contornos finos, útiles para medir o reconocer formas.",
             "operador de Sobel (estima el gradiente) frente a Canny (lo adelgaza a un píxel).",
             r"G_x=\begin{bmatrix}-1&0&1\\-2&0&2\\-1&0&1\end{bmatrix}"
             r"\quad G_y=\begin{bmatrix}-1&-2&-1\\0&0&0\\1&2&1\end{bmatrix}",
             "Núcleos de Sobel (Tabla 5.1): derivada en una dirección y suavizado en la otra.")
        _, _, mag = pdi.sobel(gris)
        canny_b = pdi.canny_por_pasos(gris, 1.1, 40, 100)["final"]
        fila([(pdi.a_visible(mag), "Sobel: magnitud del gradiente"),
              (canny_b, "Canny: bordes de 1 píxel")])
        st.markdown("##### Zoom al centro de la imagen")
        h, w = gris.shape
        zona = (slice(h // 3, h // 3 + h // 5), slice(w // 3, w // 3 + w // 5))
        fila([(pdi.ampliar(gris[zona]), "Original"), (pdi.ampliar(pdi.a_visible(mag)[zona]), "Sobel"),
              (pdi.ampliar(canny_b[zona]), "Canny")])
        observar("Sobel marca dónde cambia la intensidad, pero con trazos gruesos y difusos. "
                 "Canny deja una sola línea por borde: es lo que se necesita para medir contornos.")

    with t3:
        caso("detectar bordes en una foto con ruido (poca luz o sensor de baja calidad).",
             "suavizado gaussiano antes de derivar, primera etapa de Canny.",
             r"G(x,y)=\frac{1}{2\pi\sigma^2}\,e^{-\frac{x^2+y^2}{2\sigma^2}}",
             "Ecuación 5.10: σ controla el ancho del filtro; derivar amplifica el ruido.")
        c1, c2 = st.columns(2)
        ruido = c1.slider("Ruido añadido", 0, 40, 20)
        sig_r = c2.slider("Suavizado σ antes de detectar", 0.5, 4.0, 2.5, 0.25)
        ruidosa = pdi.ruido_gaussiano(gris, ruido)
        sin = pdi.canny_por_pasos(ruidosa, 0.5, 40, 100)["final"]
        con = pdi.canny_por_pasos(ruidosa, sig_r, 40, 100)["final"]
        fila([(ruidosa, f"Imagen con ruido (σ = {ruido})"),
              (sin, f"Casi sin suavizar · {coma(pdi.porcentaje_bordes(sin), 1)} % borde"),
              (con, f"Con σ = {coma(sig_r, 2)} · {coma(pdi.porcentaje_bordes(con), 1)} % borde")])
        observar("el ruido llena la imagen de bordes falsos. Sube σ hasta que desaparezcan: "
                 "por eso Canny siempre suaviza antes de buscar bordes.")


# ---------------------------------------------------------------------------
# Módulo 6. Casos de aplicación
# ---------------------------------------------------------------------------
elif modulo == NOMBRES[6]:
    encabezado(modulo)
    t1, t2, t3 = st.tabs(["Digitalizar un documento", "Contar monedas", "Realzar una retinografía"])

    with t1:
        caso("escanear una hoja con sombra y obtener una copia en blanco y negro legible.",
             "umbral fijo, Otsu o umbral adaptativo (módulo 4).",
             r"T(x,y)=\mu(x,y)-C",
             "El umbral local se adapta a la iluminación de cada zona de la hoja.")
        doc = pdi.a_gris(cargar_ejemplo("Documento escaneado"))
        metodo = st.radio("Método", ["Umbral fijo (T = 160)", "Otsu", "Adaptativo"],
                          index=2, horizontal=True)
        if metodo.startswith("Umbral"):
            salida = pdi.umbral_fijo(doc, 160)
        elif metodo == "Otsu":
            salida = pdi.umbral_otsu(doc, 1)[1]
        else:
            salida = pdi.umbral_adaptativo(doc, "Gaussiano", 35, 10)
        fila([(doc, "Antes: foto de la hoja"), (salida, f"Después: {metodo}")])
        resultado("solo el adaptativo deja legible toda la hoja; los métodos con un único umbral "
                  "pierden el texto de la zona en sombra.")
        descargar(salida, "documento_binarizado.png")

    with t2:
        caso("contar automáticamente las piezas sobre una superficie.",
             "suavizado (módulo 3), Otsu (módulo 4), apertura 3 × 3 y componentes conectados.",
             r"T^{*}=\arg\max_t\,\sigma_B^2(t)",
             "Luego se cuentan las regiones blancas conectadas (vecindad de 8) con área válida.")
        area = st.slider("Área mínima de una moneda (píxeles)", 20, 500, 100, 10)
        rc = pdi.contar_objetos(pdi.a_gris(cargar_ejemplo("Monedas")), area)
        fila([(rc["binaria"], f"1 · Otsu separa las monedas (T = {rc['t']})"),
              (rc["componentes"], f"2 · Cada región, un color ({rc['regiones']})"),
              (rc["marcada"], f"3 · Resultado: {rc['cuenta']} monedas")])
        metricas([("Monedas contadas", f"{rc['cuenta']} de 24")])
        resultado("cuenta 22 de 24 sin intervención. Las 2 que faltan están en la zona roja: el "
                  "fondo ahí está más iluminado y se unió a ellas. En una línea industrial se "
                  "controla la luz para evitarlo.")

    with t3:
        caso("hacer más visibles los vasos sanguíneos para el especialista.",
             "canal verde (módulo 1) y ecualización adaptativa CLAHE (módulo 2).",
             r"s_k=(L-1)\sum_{j=0}^{k}p(r_j)",
             "CLAHE aplica esta ecualización por regiones de 8 × 8 y recorta los picos del "
             "histograma para no amplificar el ruido.")
        limite = st.slider("Límite de contraste de CLAHE", 1.0, 6.0, 3.0, 0.5)
        ret = cargar_ejemplo("Retinografía")
        verde, realce = pdi.realzar_retina(ret, limite)
        fila([(ret, "Antes: retinografía"), (realce, f"Después: canal verde + CLAHE ({coma(limite, 1)})")])
        h, w = verde.shape
        zona = (slice(h // 3, h // 3 + h // 4), slice(w // 2, w // 2 + w // 4))
        st.markdown("##### Zoom a una zona con vasos finos")
        c1, c2, _ = st.columns(3)
        with c1:
            ver(pdi.ampliar(ret[zona]), "Antes")
        with c2:
            ver(pdi.ampliar(realce[zona]), "Después")
        metricas([("Contraste del canal verde (desv. estándar)",
                   f"{coma(verde.std(), 1)} → {coma(realce.std(), 1)}")])
        resultado("los vasos finos, casi invisibles en la foto original, se distinguen con claridad. "
                  "Es un apoyo visual, no un diagnóstico.")

navegacion(modulo)