"""
Algoritmos de procesamiento digital de imágenes (lógica, sin interfaz).
Laboratorio de PDI - Grupo 09 - Computación Visual - FISI-UNMSM

Todas las funciones reciben y devuelven matrices de NumPy (uint8),
de modo que pueden probarse por separado de la interfaz.
"""
import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Capítulo I. Fundamentos
# ---------------------------------------------------------------------------
def a_gris(bgr):
    """Y = 0.299 R + 0.587 G + 0.114 B."""
    if bgr.ndim == 2:
        return bgr
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def separar_canales(bgr):
    """Devuelve cada canal pintado en su color, para verlo en pantalla."""
    b, g, r = cv2.split(bgr)
    cero = np.zeros_like(b)
    rojo = cv2.merge([cero, cero, r])
    verde = cv2.merge([cero, g, cero])
    azul = cv2.merge([b, cero, cero])
    return rojo, verde, azul


def reducir_resolucion(gris, factor):
    """Reduce la imagen 'factor' veces y la vuelve a ampliar (se ven los píxeles)."""
    alto, ancho = gris.shape
    chica = cv2.resize(gris, (max(1, ancho // factor), max(1, alto // factor)),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(chica, (ancho, alto), interpolation=cv2.INTER_NEAREST), chica.shape


def reducir_bits(gris, bits):
    """Cuantiza a 2^bits niveles de gris."""
    niveles = 2 ** bits
    paso = 256 / niveles
    indice = np.floor(gris / paso)
    return np.clip(indice * 255 / max(niveles - 1, 1), 0, 255).astype(np.uint8)


def marcar_zona(gris, x, y, tam=5):
    """Dibuja un recuadro rojo sobre la zona de tam x tam y una mira amarilla alrededor."""
    marcada = cv2.cvtColor(gris, cv2.COLOR_GRAY2BGR)
    cx, cy = x + tam // 2, y + tam // 2
    cv2.rectangle(marcada, (x - 2, y - 2), (x + tam + 1, y + tam + 1), (0, 0, 255), 2)
    cv2.rectangle(marcada, (cx - 18, cy - 18), (cx + 18, cy + 18), (0, 215, 255), 2)
    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        cv2.line(marcada, (cx + 18 * dx, cy + 18 * dy), (cx + 28 * dx, cy + 28 * dy),
                 (0, 215, 255), 2)
    return marcada


# ---------------------------------------------------------------------------
# Capítulo II. Histograma
# ---------------------------------------------------------------------------
def histograma(gris):
    return cv2.calcHist([gris], [0], None, [256], [0, 256]).ravel()


def brillo_contraste(gris, alfa, beta):
    """g(x, y) = alfa * f(x, y) + beta, recortado a 0-255."""
    return cv2.convertScaleAbs(gris, alpha=alfa, beta=beta)


def ecualizar(gris):
    return cv2.equalizeHist(gris)


def clahe(gris, limite, bloques):
    return cv2.createCLAHE(clipLimit=limite, tileGridSize=(bloques, bloques)).apply(gris)


def acumulado(gris):
    """Función de distribución acumulada normalizada (0 a 1)."""
    h = histograma(gris)
    return np.cumsum(h) / h.sum()


# ---------------------------------------------------------------------------
# Capítulo III. Ruido y filtros
# ---------------------------------------------------------------------------
def ruido_gaussiano(gris, sigma, semilla=0):
    rng = np.random.default_rng(semilla)
    ruido = rng.normal(0, sigma, gris.shape)
    return np.clip(gris.astype(float) + ruido, 0, 255).astype(np.uint8)


def ruido_sal_pimienta(gris, porcentaje, semilla=0):
    rng = np.random.default_rng(semilla)
    salida = gris.copy()
    mascara = rng.random(gris.shape)
    p = porcentaje / 100
    salida[mascara < p / 2] = 0
    salida[(mascara >= p / 2) & (mascara < p)] = 255
    return salida


def filtrar(gris, tipo, k, sigma=0):
    if tipo == "Media":
        return cv2.blur(gris, (k, k))
    if tipo == "Gaussiano":
        return cv2.GaussianBlur(gris, (k, k), sigma)
    return cv2.medianBlur(gris, k)


def ecm(a, b):
    """Error cuadrático medio entre dos imágenes."""
    return float(np.mean((a.astype(float) - b.astype(float)) ** 2))


KERNEL_MEDIA = np.ones((3, 3)) / 9
KERNEL_GAUSS = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 16


def convolucion_3x3(ventana, tipo):
    """Calcula a mano el píxel central filtrado y devuelve los pasos."""
    v = ventana.astype(float)
    if tipo == "Mediana":
        ordenados = np.sort(v.ravel())
        return int(ordenados[4]), ordenados
    kernel = KERNEL_MEDIA if tipo == "Media" else KERNEL_GAUSS
    return int(round(float(np.sum(v * kernel)))), kernel


def buscar_pixel_ruidoso(gris, ruidosa, margen=15):
    """Devuelve (x, y) del píxel que más cambió por el ruido (lejos de los bordes)."""
    alto, ancho = gris.shape
    diff = np.abs(ruidosa.astype(float) - gris.astype(float))
    diff[:margen, :] = diff[-margen:, :] = 0
    diff[:, :margen] = diff[:, -margen:] = 0
    if diff.max() == 0:
        return ancho // 2, alto // 2
    y, x = np.unravel_index(np.argmax(diff), diff.shape)
    return int(x), int(y)


def recorte_3x3(ruidosa, x, y, radio=7):
    """Amplía el vecindario de (x, y): rojo = ventana 3x3, amarillo = píxel central."""
    alto, ancho = ruidosa.shape
    r = max(1, min(radio, x, y, ancho - 1 - x, alto - 1 - y))
    parche = ruidosa[y - r:y + r + 1, x - r:x + r + 1]
    escala = max(12, 220 // parche.shape[0])
    ampliada = cv2.resize(parche, (parche.shape[1] * escala, parche.shape[0] * escala),
                          interpolation=cv2.INTER_NEAREST)
    bgr = cv2.cvtColor(ampliada, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(bgr, ((r - 1) * escala, (r - 1) * escala),
                  ((r + 2) * escala, (r + 2) * escala), (0, 0, 255), 2)
    cv2.rectangle(bgr, (r * escala, r * escala),
                  ((r + 1) * escala, (r + 1) * escala), (0, 215, 255), 2)
    return bgr


# ---------------------------------------------------------------------------
# Capítulo IV. Umbralización
# ---------------------------------------------------------------------------
def umbral_fijo(gris, t):
    """Ecuación IV-1: g = 255 si f >= T; g = 0 si f < T."""
    return np.where(gris >= t, 255, 0).astype(np.uint8)


def porcentaje_blanco(mascara):
    return 100 * np.count_nonzero(mascara) / mascara.size


def umbral_otsu(gris, k_previo=5):
    """Otsu con OpenCV. Clases: C0 = niveles 0..T y C1 = niveles T+1..255 (sección 4.3.1)."""
    if k_previo > 1:
        gris = cv2.GaussianBlur(gris, (k_previo, k_previo), 0)
    t, binaria = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return int(t), binaria, gris


def curva_otsu(gris):
    """Varianza entre clases sigma_B^2(t) para t = 0..255 (Ecuación IV-4)."""
    p = histograma(gris) / gris.size
    niveles = np.arange(256)
    w0 = np.cumsum(p)
    w1 = 1 - w0
    mu_acum = np.cumsum(p * niveles)
    mu_total = mu_acum[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        mu0 = mu_acum / w0
        mu1 = (mu_total - mu_acum) / w1
        sigma_b = w0 * w1 * (mu0 - mu1) ** 2
    return np.nan_to_num(sigma_b)


def umbral_adaptativo(gris, metodo, bloque, c):
    m = cv2.ADAPTIVE_THRESH_MEAN_C if metodo == "Media" else cv2.ADAPTIVE_THRESH_GAUSSIAN_C
    return cv2.adaptiveThreshold(gris, 255, m, cv2.THRESH_BINARY, bloque, c)


# ---------------------------------------------------------------------------
# Capítulo V. Bordes
# ---------------------------------------------------------------------------
def perfil_fila(gris, y, ruido=0, sigma=0, semilla=0):
    """Intensidad de una fila (original y con ruido) y su derivada sin y con suavizado."""
    original = gris[y].astype(float)
    con_ruido = ruido_gaussiano(gris, ruido, semilla)[y].astype(float) if ruido > 0 else original
    if sigma > 0:
        r = int(np.ceil(4 * sigma))
        g = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sigma ** 2))
        suave = np.convolve(np.pad(con_ruido, r, mode="edge"), g / g.sum(), mode="valid")
    else:
        suave = con_ruido
    return original, con_ruido, np.gradient(con_ruido), np.gradient(suave)


def picos_fuertes(d, fraccion=0.5):
    """Número de máximos locales de |d| que superan una fracción del máximo."""
    a = np.abs(d)
    if a.max() == 0:
        return 0
    es_pico = (a[1:-1] >= a[:-2]) & (a[1:-1] > a[2:]) & (a[1:-1] >= fraccion * a.max())
    return int(es_pico.sum())


def suavizar_sigma(gris, sigma):
    """Filtro gaussiano definido por σ. La ventana cubre ±2σ (σ = 1,1 → 5 × 5,
    que es el suavizado 5 × 5 usado en el informe)."""
    if sigma <= 0:
        return gris.copy()
    k = max(3, 2 * int(round(2 * sigma)) + 1)
    if abs(sigma - 1.1) < 1e-6:
        # σ = 1,1 es el filtro 5 × 5 por defecto de OpenCV (el del informe)
        return cv2.GaussianBlur(gris, (5, 5), 0)
    return cv2.GaussianBlur(gris, (k, k), sigma)


def perfil_escalon(ruido, sigma, n=200, amplitud=40, semilla=0):
    """Figura 5.1: borde en escalón con ruido, su derivada sin suavizar y suavizada."""
    rng = np.random.default_rng(semilla)
    x = np.arange(n)
    ideal = np.where(x < n // 2, 50.0, 50.0 + amplitud)
    con_ruido = ideal + rng.normal(0, ruido, n)
    derivada = np.gradient(con_ruido)                       # diferencia central (5.4)
    if sigma > 0:
        r = int(np.ceil(4 * sigma))
        g = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sigma ** 2))
        suave = np.convolve(np.pad(con_ruido, r, mode="edge"), g / g.sum(), mode="valid")
    else:
        suave = con_ruido
    return x, ideal, con_ruido, derivada, np.gradient(suave)


def sobel(gris, sigma=0):
    suave = suavizar_sigma(gris, sigma)
    gx = cv2.Sobel(suave, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(suave, cv2.CV_64F, 0, 1, ksize=3)
    return gx, gy, np.hypot(gx, gy)


def a_visible(m, realce=True):
    """Escala cualquier matriz a 0-255 para mostrarla (la raíz solo aclara la vista)."""
    m = np.abs(m)
    if realce:
        m = np.sqrt(m)
    return (255 * m / m.max()).astype(np.uint8) if m.max() > 0 else m.astype(np.uint8)


def supresion_no_maximos(magnitud, angulo):
    """Sección 5.4.3: conserva el píxel si es mayor o igual que sus dos vecinos
    en la dirección del gradiente, redondeada a 0°, 45°, 90° o 135°."""
    a = ((angulo % 180 + 22.5) // 45).astype(int) % 4
    m = np.pad(magnitud, 1)
    c = m[1:-1, 1:-1]
    vecinos = {
        0: (m[1:-1, :-2], m[1:-1, 2:]),   # 0°: izquierda y derecha
        1: (m[2:, 2:], m[:-2, :-2]),      # 45° (y hacia abajo en la imagen)
        2: (m[:-2, 1:-1], m[2:, 1:-1]),   # 90°: arriba y abajo
        3: (m[2:, :-2], m[:-2, 2:]),      # 135°
    }
    salida = np.zeros_like(magnitud)
    for d, (v1, v2) in vecinos.items():
        es_max = (a == d) & (c >= v1) & (c >= v2)
        salida[es_max] = c[es_max]
    return salida


def histeresis(delgado, bajo, alto):
    """Sección 5.4.4: un borde débil se acepta si está conectado (vecindad de 8)
    con un borde fuerte mediante píxeles que superan el umbral bajo."""
    candidatos = (delgado >= bajo).astype(np.uint8)
    n, etiquetas = cv2.connectedComponents(candidatos, connectivity=8)
    fuertes = np.unique(etiquetas[delgado >= alto])
    aceptado = np.isin(etiquetas, fuertes[fuertes > 0])
    return (aceptado * 255).astype(np.uint8)


def canny_por_pasos(gris, sigma, bajo, alto):
    """Las cuatro etapas del detector de Canny (Figura 5.4)."""
    suave = suavizar_sigma(gris, sigma)
    gx = cv2.Sobel(suave, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(suave, cv2.CV_64F, 0, 1, ksize=3)
    magnitud = np.hypot(gx, gy)
    angulo = np.degrees(np.arctan2(gy, gx))
    delgado = supresion_no_maximos(magnitud, angulo)
    fuerte = delgado >= alto
    debil = (delgado >= bajo) & ~fuerte
    propio = histeresis(delgado, bajo, alto)
    # El resultado final se toma de OpenCV (mismas cifras que el informe);
    # las etapas intermedias se calculan aquí para poder mostrarlas.
    final = cv2.Canny(suave, bajo, alto, L2gradient=True)
    colores = np.zeros((*gris.shape, 3), np.uint8)           # BGR
    colores[debil] = (0, 150, 255)                           # débil: naranja
    colores[debil & (propio > 0)] = (0, 220, 0)               # débil aceptado: verde
    colores[fuerte] = (255, 255, 255)                        # fuerte: blanco
    return dict(suave=suave, magnitud=magnitud, delgado=delgado, final=final, gx=gx, gy=gy,
                colores=colores, solo_alto=(fuerte * 255).astype(np.uint8),
                solo_bajo=((delgado >= bajo) * 255).astype(np.uint8),
                n_fuertes=int(fuerte.sum()), n_debiles=int(debil.sum()),
                n_debiles_ok=int((debil & (propio > 0)).sum()))


def porcentaje_bordes(bordes):
    return 100 * np.count_nonzero(bordes) / bordes.size


# ---------------------------------------------------------------------------
# Capítulo VI. Casos de aplicación
# ---------------------------------------------------------------------------
def contar_objetos(gris, area_minima=100):
    """Otsu + apertura 3 × 3 + componentes conectados + filtro de área (sección 4.5).
    Devuelve las imágenes de cada paso y el resumen del conteo."""
    area_maxima = 0.05 * gris.size
    t, binaria, suave = umbral_otsu(gris, 5)
    abierta = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(abierta, connectivity=8)

    rng = np.random.default_rng(3)
    paleta = rng.integers(60, 255, (n, 3)).astype(np.uint8)
    paleta[0] = 0
    componentes = paleta[etiquetas]

    marcada = cv2.cvtColor(gris, cv2.COLOR_GRAY2BGR)
    cuenta, chicas, grandes = 0, 0, 0
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < area_minima:
            chicas += 1
            continue
        if area > area_maxima:
            grandes += 1
            cv2.rectangle(marcada, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(marcada, "fondo", (x + 4, y + 16), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 0, 255), 1, cv2.LINE_AA)
            continue
        cuenta += 1
        cv2.rectangle(marcada, (x, y), (x + w, y + h), (0, 140, 255), 2)
        cv2.putText(marcada, str(cuenta), (x + 2, y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    return dict(suave=suave, t=t, binaria=binaria, abierta=abierta,
                componentes=componentes, marcada=marcada, regiones=n - 1,
                cuenta=cuenta, chicas=chicas, grandes=grandes)


def marcar_objetos(gris, mascara, area_minima=100):
    """Cuenta las regiones blancas (tras una apertura 3 × 3) y las enmarca sobre la imagen.
    Se ignoran regiones muy pequeñas y muy grandes (más del 5 % de la imagen)."""
    limpia = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(limpia, connectivity=8)
    marcada = cv2.cvtColor(gris, cv2.COLOR_GRAY2BGR)
    cuenta = 0
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area_minima <= area <= 0.05 * gris.size:
            cuenta += 1
            cv2.rectangle(marcada, (x, y), (x + w, y + h), (0, 140, 255), 2)
    return marcada, cuenta


def superponer(gris, bordes, color=(0, 0, 255)):
    """Pinta los bordes (en rojo) sobre la imagen original."""
    salida = cv2.cvtColor(gris, cv2.COLOR_GRAY2BGR)
    salida[bordes > 0] = color
    return salida


def zona_sombra(gris):
    """Recorte del tercio más oscuro (por columnas) de la imagen."""
    h, w = gris.shape
    tercio = w // 3
    medias = [gris[:, i * tercio:(i + 1) * tercio].mean() for i in range(3)]
    i = int(np.argmin(medias))
    return slice(h // 6, h // 6 + h // 2), slice(i * tercio, (i + 1) * tercio)


def ampliar(img, factor=2):
    return cv2.resize(img, None, fx=factor, fy=factor, interpolation=cv2.INTER_NEAREST)


def realzar_retina(bgr, limite=3.0):
    verde = bgr[:, :, 1] if bgr.ndim == 3 else bgr
    return verde, clahe(verde, limite, 8)