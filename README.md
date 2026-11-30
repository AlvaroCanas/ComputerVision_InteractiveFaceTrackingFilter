# Filtro AR interactivo con seguridad óptica

Aplicación de visión por ordenador en tiempo real con webcam que combina un **sistema de seguridad por secuencia de colores** con un **filtro de máscaras AR** controlado con la mano (botones virtuales "Air-Touch").

> Proyecto final de **Visión por Ordenador I** · Ingeniería Matemática · Comillas ICAI · Curso 2026/2027

---

## Índice

1. [Descripción](#descripción)
2. [Cómo funciona](#cómo-funciona)
3. [Estructura del repositorio](#estructura-del-repositorio)
4. [Uso](#uso)
5. [Controles](#controles)
6. [Parámetros configurables](#parámetros-configurables)
7. [Añadir tus propias máscaras](#añadir-tus-propias-máscaras)
8. [Técnicas utilizadas](#técnicas-utilizadas)
9. [Solución de problemas](#solución-de-problemas)
10. [Limitaciones conocidas](#limitaciones-conocidas)
11. [Declaración de uso de IA](#declaración-de-uso-de-ia)
12. [Autoría](#autoría)

---

## Descripción

El programa abre la cámara y funciona en dos fases:

1. **Sistema de seguridad (bloqueado).** Hay que mostrar a la cámara tres bolas de color en el orden correcto: **rojo → verde → azul**. Tras cada acierto hay que retirar la bola antes de enseñar la siguiente. Un color incorrecto o tardar demasiado reinicia la secuencia.
2. **Sistema propuesto (desbloqueado).**
   - Un **filtro AR** coloca una máscara PNG sobre la cara, ajustando posición, rotación y escala mediante una transformación afín.
   - Una **interfaz Air-Touch** permite cambiar de máscara, quitarla o activar el modo *debug* tocando botones virtuales con la punta del dedo índice.

Además, la salida muestra los **FPS** en pantalla y se puede **grabar el resultado en vídeo** (con los FPS incrustados).

Desarrollado en Windows con **Python 3.9.11** y una webcam. Las versiones de las librerías están en `requirements.txt`.

## Cómo funciona

```text
Cámara ─► Corrección de distorsión ─► Espejo ─┬─► [BLOQUEADO] Sistema de seguridad
(cv2)     (parámetros de calibración)         │      HSV → inRange → apertura → contornos → máquina de estados
                                              │
                                              └─► [DESBLOQUEADO] MediaPipe (mano + cara)
                                                     ├─ Dedo índice → botones Air-Touch
                                                     └─ Ojos + boca → transformación afín → máscara PNG (mezcla alfa)
                                                                          │
                                  FPS / indicador REC ◄───────────────────┘ ─► Ventana y grabación (.mp4)
```

### 1. Calibración de la cámara (offline)
`src/calibracion_camara.py` detecta las esquinas de un tablero de ajedrez en varias fotos (`cv2.findChessboardCorners` + `cv2.cornerSubPix`) y calcula la matriz intrínseca y los coeficientes de distorsión con `cv2.calibrateCamera`. El resultado se guarda en `data/parametros_camara.npz` (`mtx`, `dist`, `rms`, `size`, `n_fotos`).

Al arrancar, `main.py` carga esos parámetros, precalcula los mapas de corrección con `cv2.initUndistortRectifyMap` y corrige cada fotograma con `cv2.remap`. Si no existe el archivo, o la cámara entrega una resolución distinta de la de calibración, la corrección se desactiva y se avisa por consola.

| Parámetro | Valor de la calibración incluida |
|---|---|
| Tablero | 7 × 5 esquinas internas |
| Tamaño de casilla | 16.25 × 16.66 mm |
| Fotos válidas | 32 |
| Resolución | 1280 × 720 |
| Error RMS de reproyección | 0.281 px |

> Estos valores corresponden a la cámara del autor. **Cada cámara necesita su propia calibración** (ver [Uso](#1-calibrar-la-cámara-opcional-pero-recomendado)).

### 2. Sistema de seguridad (`src/sistema_seguridad.py`)
- **Detección de patrones:** cada fotograma se pasa a HSV y, para cada color (rojo, verde, azul), se umbraliza con `cv2.inRange` (el rojo usa dos rangos porque el matiz da la vuelta en 0/180). Se limpia con una **apertura morfológica** (elipse 5×5) y se buscan contornos externos. Un contorno solo es válido si su área supera `AREA_MIN`. Si hay varios colores a la vez, se toma el de mayor área.
- **Extracción de información:** una **máquina de estados** con estabilidad temporal:

```text
ESPERANDO ──(color visible)──► CONFIRMANDO ──(estable N frames)──► RETIRADA ──(sin bola N frames)──► ESPERANDO
    ▲                              │ (color cambia: se descarta)                                         │
    └──────────────────────────────┴─────────────────────────────────────────────────────────────────────┘
```

  - Aciertos: avanza un paso; al completar la secuencia el sistema se desbloquea.
  - Fallos (color incorrecto) o **timeout** (más de `TIMEOUT_S` segundos esperando tras el primer color): vuelve al primer paso y muestra un mensaje de error.
- **Retroalimentación visual:** banda superior con el estado, recuadro sobre la bola detectada e indicador inferior de progreso (una bola por paso).

### 3. Filtro AR (`src/main.py`)
- **MediaPipe Face Mesh** proporciona los puntos de anclaje en el fotograma: ojo izquierdo (landmark 33), ojo derecho (263) y boca (13).
- Cada máscara tiene definidos en su PNG los tres mismos puntos. `cv2.getAffineTransform` calcula la transformación afín que lleva los puntos del PNG a los de la cara, `cv2.warpAffine` deforma la máscara y se **mezcla con el fotograma usando el canal alfa**.
- Si los tres puntos quedan casi alineados (triángulo degenerado), la máscara se omite en ese fotograma para evitar una matriz inestable.

### 4. Interfaz Air-Touch (`src/interfaz.py`)
- **MediaPipe Hands** localiza la punta del dedo índice.
- Los botones son rectángulos con detección de colisión punto-rectángulo y un **antirrebote** de `ANTIRREBOTE` segundos entre pulsaciones. Hay un botón por máscara, uno de **"Sin mascara"** y otro de **Debug ON/OFF**.
- Se dibujan con esquinas redondeadas, sombra y fondo translúcido; el botón activo y el *hover* tienen un estilo distinto.

### 5. Salida de vídeo
- **FPS** reales entre fotogramas, suavizados con una media móvil exponencial (`ALPHA_FPS`) y mostrados en un panel.
- **Grabación** a `.mp4` con `cv2.VideoWriter`. El indicador `REC` se dibuja *después* de escribir el fotograma, así que no aparece en el vídeo, pero los FPS sí.

---

## Estructura del repositorio

```text
.
├── src/
│   ├── main.py                 # Bucle principal: captura, corrección, seguridad, MediaPipe, máscaras, grabación
│   ├── sistema_seguridad.py    # Clase SistemaSeguridad: segmentación HSV y máquina de estados
│   ├── interfaz.py             # Botones Air-Touch, colisiones, paneles, FPS, REC y capa de debug
│   └── calibracion_camara.py   # Calibración offline con tablero de ajedrez
├── assets/
│   ├── mask_1.png              # Máscara "Perro"
│   ├── mask_2.png              # Máscara "Noel"
│   ├── mask_3.png              # Máscara "Gafas"
│   ├── mask_4.png              # Máscara "M. Jackson"
│   └── mask_5.png              # Máscara "Einstein"
├── data/
│   ├── patrones_calibracion/   # Fotos del tablero (no versionadas; solo .gitkeep)
│   └── parametros_camara.npz   # Parámetros de calibración generados (no versionado)
├── grabaciones/                # Vídeos grabados desde la aplicación
├── requirements.txt            # Dependencias
├── .gitignore
└── README.md
```

---

## Uso

### 1. Calibrar la cámara (opcional pero recomendado)

1. Imprime un tablero de ajedrez de **7 × 5 esquinas internas** y mide el lado de sus casillas. Si usas otro tablero, edita `CHESSBOARD_SHAPE`, `DX` y `DY` en `src/calibracion_camara.py`.
2. Haz entre 15 y 30 fotos **con tu cámara y a la misma resolución con la que usarás la aplicación**, variando posición, distancia e inclinación del tablero.
3. Guárdalas como `.jpg` en `data/patrones_calibracion/`.
4. Ejecuta:

```bash
python src/calibracion_camara.py
```

Se imprimen el número de fotos válidas, el error RMS, la matriz intrínseca y los coeficientes de distorsión, y se genera `data/parametros_camara.npz`. Con `SHOW_DEBUG = True` en el script se visualizan las esquinas detectadas en cada foto.

Si saltas este paso, la aplicación funciona igualmente, sin corrección de distorsión.

### 2. Ejecutar la aplicación

```bash
python src/main.py
```

1. **Desbloqueo.** Muestra a la cámara una bola **roja**; cuando aparezca `RETIRE LA BOLA`, retírala. Repite con **verde** y luego **azul**. Cada paso debe completarse antes de `TIMEOUT_S` segundos.
2. **Filtro.** Al desbloquear verás tu cara con la máscara seleccionada. Acerca el dedo índice a los botones superiores para cambiar de máscara, quitarla o activar el modo debug.
3. **Salir** con `q`.

---

## Controles

| Acción | Cómo |
|---|---|
| Cambiar de máscara / quitarla | Tocar el botón correspondiente con el dedo índice |
| Activar/desactivar modo debug | Botón `Debug` (dedo índice) |
| Empezar a grabar | Tecla `r` |
| Parar de grabar | Tecla `s` |
| Salir | Tecla `q` |

Las grabaciones se guardan en `grabaciones/grabacion_AAAAMMDD_HHMMSS.mp4`. Si sales con `q` mientras grabas, el archivo se cierra correctamente.

El **modo debug** dibuja el recuadro de la cara, el triángulo ojos-boca y el esqueleto de la mano; durante el bloqueo, el sistema de seguridad muestra además el área de cada candidato (`DEBUG_DETECCION`).

---

## Parámetros configurables

### `src/sistema_seguridad.py`

| Constante | Valor | Significado |
|---|---|---|
| `SECUENCIA_OBJETIVO` | `["ROJO", "VERDE", "AZUL"]` | Orden de la secuencia de desbloqueo |
| `COLOR_RANGES` | rangos HSV | Rango de matiz/saturación/valor de cada color |
| `AREA_MIN` | `40000` | Área mínima (px²) de un contorno para considerarlo bola |
| `FRAMES_CONFIRMACION` | `5` | Fotogramas seguidos con el mismo color para aceptarlo |
| `FRAMES_RETIRADA` | `5` | Fotogramas seguidos sin bola para dar por retirada |
| `TIMEOUT_S` | `5.0` | Segundos máximos entre colores antes de reiniciar |
| `DEBUG_DETECCION` | `True` | Dibuja el área de los candidatos |

> `AREA_MIN` y los rangos HSV dependen de la cámara, la iluminación y el tamaño de las bolas: si no detecta, activa `DEBUG_DETECCION`, mira el área que se muestra y ajusta.

### `src/main.py`

| Constante | Significado |
|---|---|
| `CAMERA_ID` | Índice de la cámara (0 por defecto) |
| `ALPHA_FPS` | Suavizado de los FPS (0.1 ≈ media de ~10 fotogramas) |
| `MASKS_DATA` | Lista de máscaras y sus puntos de anclaje |

### `src/interfaz.py`
Colores, tamaños y estilo de la interfaz, y `ANTIRREBOTE` (segundos entre pulsaciones de botones).

---

## Añadir tus propias máscaras

1. Crea un PNG **con canal alfa** (fondo transparente) y cópialo a `assets/`.
2. Mide en píxeles, **sobre ese PNG**, dónde caen el ojo izquierdo, el ojo derecho y la boca. Usa los mismos puntos que ya tienen las máscaras existentes como referencia (`eye_left` es el landmark 33, `eye_right` el 263 y `mouth` el 13 de Face Mesh).
3. Añade una entrada en `MASKS_DATA` (`src/main.py`):

```python
{"path": os.path.join(SCRIPT_DIR, "../assets/mask_6.png"), "name": "Mi mascara",
 "eye_left": (x, y), "eye_right": (x, y), "mouth": (x, y)},
```

Los botones se generan solos a partir de la lista. Mantén los nombres cortos para que quepan en el botón. Si un PNG no se encuentra, simplemente no se carga.

---

## Técnicas utilizadas

| Técnica | Dónde |
|---|---|
| Modelo pin-hole, calibración con tablero, error de reproyección, corrección de distorsión | `calibracion_camara.py`, `main.py` |
| Espacio de color HSV y umbralización por rangos (`cv2.inRange`) | `sistema_seguridad.py` |
| Morfología (apertura), contornos y área | `sistema_seguridad.py` |
| Máquina de estados con estabilidad temporal | `sistema_seguridad.py` |
| Transformación afín (3 puntos), `warpAffine` y mezcla alfa | `main.py` |
| Dibujo con OpenCV, medida de FPS y `VideoWriter` | `interfaz.py`, `main.py` |
| **MediaPipe** Face Mesh y Hands | `main.py` |

> **Nota:** MediaPipe (modelos de aprendizaje automático preentrenados) es la única parte que no es visión clásica. Se usa para localizar los puntos de la cara y de la mano.

---

## Solución de problemas

| Problema | Posible solución |
|---|---|
| La cámara no abre (el programa se cierra nada más arrancar) / ventana negra | Prueba otro `CAMERA_ID` (1, 2...). Cierra otras apps que usen la cámara |
| Falla `cv2.CAP_DSHOW` en Linux/macOS | En `main.py`, cambia `cv2.VideoCapture(CAMERA_ID, cv2.CAP_DSHOW)` por `cv2.VideoCapture(CAMERA_ID)` |
| `[AVISO] No hay parámetros de calibración` | Normal si no has calibrado; ejecuta `python src/calibracion_camara.py` |
| `[AVISO] La cámara da ... y la calibración es de ...` | La resolución no coincide con la de calibración; recalibra con la resolución que uses |
| El rojo/verde/azul no se detecta | Activa `DEBUG_DETECCION`, revisa el área mostrada y ajusta `AREA_MIN` o `COLOR_RANGES`; mejora la iluminación |
| "TIEMPO AGOTADO" constantemente | Aumenta `TIMEOUT_S` o ten las bolas a mano |
| Máscara desalineada | Revisa los puntos de anclaje de esa máscara en `MASKS_DATA` |
| Pocos FPS | Cierra otros programas, reduce la resolución de captura o desactiva el modo debug |
| Error al instalar `mediapipe` | Comprueba que el entorno usa Python 3.9.11 (`python --version`) y que las librerías coinciden con `requirements.txt` |

---

## Limitaciones conocidas

- El filtro necesita ver la cara de frente; con giros muy fuertes o poca luz el seguimiento se pierde.
- El sistema de seguridad es sensible a la iluminación y a objetos de colores similares en el fondo.
- Solo se procesa una cara y una mano.
- La corrección de distorsión exige que la resolución de captura coincida con la de calibración.
- El proyecto se ha desarrollado y probado en Windows.

## Declaración de uso de IA

Se ha utilizado un asistente de IA (Claude, de Anthropic) como **asistente de programación**. El diseño del sistema, la lógica y el código han sido concebidos por los autores; Claude ha ayudado con el trabajo más tedioso de escribir código y con el uso de librerías que no conocíamos (por ejemplo, MediaPipe).

## Autoría

Proyecto académico desarrollado por **Álvaro Cañas** ([@AlvaroCanas](https://github.com/AlvaroCanas)) y **Cayetana de la Serna** ([@CayetanadelaSerna](https://github.com/CayetanadelaSerna)) para la asignatura *Visión por Ordenador I* (Comillas ICAI, 2026/2027).
