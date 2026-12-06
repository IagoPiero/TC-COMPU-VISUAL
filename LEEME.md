# Laboratorio de Procesamiento Digital de Imágenes — Grupo 09

Aplicación didáctica (Python + OpenCV + Streamlit) que acompaña el informe.
Cada módulo corresponde a un capítulo.

| Módulo | Capítulo | Contenido |
|---|---|---|
| 1. La imagen como matriz | I | Canales RGB, gris, matriz 5 × 5, resolución y bits |
| 2. Histograma y contraste | II | Brillo/contraste, ecualización, CLAHE |
| 3. Ruido y filtros | III | Ruido gaussiano y sal y pimienta; media, gaussiano, mediana; ECM; convolución 3 × 3 paso a paso |
| 4. Umbralización | IV | Umbral fijo, Otsu con su curva σ²B, umbral adaptativo |
| 5. Detección de bordes | V | Sobel (Gx, Gy, magnitud) y Canny en 5 pasos |
| 6. Casos de aplicación | — | Documento, conteo de monedas, retinografía |

## Archivos

- `app.py` — interfaz (Streamlit)
- `procesamiento.py` — algoritmos (OpenCV y NumPy), separados de la interfaz
- `imagenes/` — imágenes de prueba de scikit-image (van der Walt et al., 2014)
- `requirements.txt` — librerías necesarias
- `.streamlit/config.toml` — colores y tema de la aplicación (carpeta oculta, no borrarla)

## Requisito previo

Python 3.10 o superior, instalado desde https://www.python.org.
En la primera pantalla del instalador marcar **«Add python.exe to PATH»**.

Comprobar en una terminal:

    py --version

Debe mostrar algo como `Python 3.12.x`.

## Ejecutar en Windows con Visual Studio Code

1. Descomprimir el zip.
2. En VS Code: **Archivo → Abrir carpeta** → elegir la carpeta `Laboratorio_PDI_Grupo09`
   (la que contiene `app.py`).
3. Abrir la terminal: **Terminal → Nueva terminal** (o `Ctrl + ñ`).

### Primera vez

Ejecutar los comandos uno por uno:

```powershell
# 1. Permitir la activación de entornos virtuales (solo una vez por computadora; responder S)
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

# 2. Crear el entorno virtual
py -m venv venv

# 3. Activarlo (debe aparecer "(venv)" al inicio de la línea)
.\venv\Scripts\Activate.ps1

# 4. Actualizar pip e instalar las librerías
python -m pip install --upgrade pip
pip install -r requirements.txt

# 5. Ejecutar la aplicación
streamlit run app.py
```

La aplicación se abre en el navegador en http://localhost:8501 y funciona sin internet.
Si Streamlit pide un correo («Email:») en la terminal, presionar Enter para omitirlo.

### Siguientes veces

```powershell
.\venv\Scripts\Activate.ps1
streamlit run app.py
```

### Detener la aplicación

`Ctrl + C` en la terminal. Para salir del entorno virtual: `deactivate`.

### Problemas frecuentes

| Error | Solución |
|---|---|
| `.\venv\Scripts\Activate.ps1 no se reconoce` | El venv no se creó. Ejecutar `dir`: si no aparece la carpeta `venv`, repetir `py -m venv venv`. |
| `python` o `py` no se reconoce, o se abre la Microsoft Store | Python no está instalado o no está en el PATH. Reinstalarlo marcando «Add python.exe to PATH» y reiniciar VS Code. |
| «La ejecución de scripts está deshabilitada» | Ejecutar `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` y responder S. |
| `streamlit no se reconoce` | El venv no está activo (falta `(venv)`). Activarlo con `.\venv\Scripts\Activate.ps1`. |

## Publicar con enlace (opcional)

1. Subir la carpeta a un repositorio de GitHub **sin la carpeta `venv`**
   (crear un archivo `.gitignore` con la línea `venv/`).
2. Entrar a https://share.streamlit.io con la cuenta de GitHub.
3. «Create app» → elegir el repositorio → archivo principal `app.py` → «Deploy».

## Resultados de referencia (coinciden con el informe)

- Otsu en «Monedas» con suavizado 5: T = 104
- Conteo de monedas: 22 de 24
