import cv2
import time

# --- CONFIGURACIÓN DE ESTILOS Y COLORES (Ajusta aquí tu diseño) ---
# Todos los colores están en BGR (formato de OpenCV)
COLOR_BOTON_ACTIVO = (190, 200, 40)   # Turquesa (acento)
COLOR_BOTON_INACTIVO = (50, 42, 38)   # Gris azulado oscuro
COLOR_BOTON_HOVER = (85, 72, 66)      # Gris algo más claro al pasar el dedo
COLOR_TEXTO = (245, 245, 245)         # Blanco suave
COLOR_TEXTO_ACTIVO = (40, 30, 20)     # Oscuro, para leer sobre el turquesa
COLOR_BORDER = (150, 140, 135)        # Gris claro (borde sutil)
COLOR_SOMBRA = (0, 0, 0)              # Sombra bajo el botón
COLOR_DEBUG_FACE = (255, 255, 0)      # Cian
COLOR_DEBUG_LINES = (255, 0, 0)       # Azul
COLOR_FINGER = (190, 200, 40)         # Puntero: mismo acento que los botones

MARGEN_PANEL = 20                     # Separación de los paneles inferiores al borde (px)
RADIO_BOTON = 14                      # Radio de las esquinas redondeadas (px)
OPACIDAD_BOTON = 0.75                 # 0 = transparente, 1 = opaco
ESCALA_TEXTO = 0.6                   # Tamaño del texto de botones y paneles

ANTIRREBOTE = 1                       # Tiempo de espera entre interacciones

def obtener_geometria_botones(w_frame, loaded_masks, show_debug_lines):
    """Genera la lista de regiones e información visual de los botones."""
    btn_w, btn_h = 130, 54
    buttons = []
    
    # Botones dinámicos para cada máscara cargada
    for idx, mask_info in enumerate(loaded_masks):
        x1 = 20 + idx * (btn_w + 10)
        y1 = 20
        buttons.append({
            "rect": (x1, y1, x1 + btn_w, y1 + btn_h),
            "label": mask_info["name"],
            "action": "SELECT_MASK",
            "val": idx
        })
        
    # Botón para quitar la máscara (val=-1: ninguna máscara seleccionada).
    x1 = 20 + len(loaded_masks) * (btn_w + 10)
    buttons.append({
        "rect": (x1, 20, x1 + btn_w, 20 + btn_h),
        "label": "Sin mascara",
        "action": "SELECT_MASK",
        "val": -1
    })

    # Botón Toggle Debug
    buttons.append({
        "rect": (w_frame - 180, 20, w_frame - 20, 20 + btn_h),
        "label": f"Debug: {'ON' if show_debug_lines else 'OFF'}",
        "action": "TOGGLE_DEBUG",
        "val": None
    })
    
    return buttons

def procesar_interaccion_botones(finger_tip, buttons, selected_mask_idx, show_debug_lines, last_touch_time):
    """Evalúa si la punta del dedo colisiona con algún botón y aplica la acción."""
    if not finger_tip:
        return selected_mask_idx, show_debug_lines, last_touch_time

    ix, iy = finger_tip
    curr_time = time.time()

    if curr_time - last_touch_time > ANTIRREBOTE:
        for btn in buttons:
            x1, y1, x2, y2 = btn["rect"]
            if x1 <= ix <= x2 and y1 <= iy <= y2:
                last_touch_time = curr_time
                if btn["action"] == "SELECT_MASK":
                    selected_mask_idx = btn["val"]
                elif btn["action"] == "TOGGLE_DEBUG":
                    show_debug_lines = not show_debug_lines
                break

    return selected_mask_idx, show_debug_lines, last_touch_time

def _rect_redondeado(img, p1, p2, color, radio, grosor=-1):
    """Dibuja un rectángulo con esquinas redondeadas (relleno si grosor=-1)."""
    x1, y1 = p1
    x2, y2 = p2
    r = min(radio, (x2 - x1) // 2, (y2 - y1) // 2)
    if grosor < 0:
        # Relleno: dos rectángulos que se cruzan + 4 círculos en las esquinas
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1, cv2.LINE_AA)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1, cv2.LINE_AA)
        for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
            cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
    else:
        # Contorno: 4 líneas rectas + 4 arcos de 90 grados
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, grosor, cv2.LINE_AA)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, grosor, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, grosor, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, grosor, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, grosor, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, grosor, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, grosor, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, grosor, cv2.LINE_AA)

def _dibujar_boton(frame, rect, label, activo, hover):
    """Dibuja un botón con sombra, esquinas redondeadas, fondo translúcido y texto centrado."""
    x1, y1, x2, y2 = rect
    margen = 6  # espacio extra alrededor del botón para que quepa la sombra

    # Se trabaja solo sobre la región del botón (más barato que copiar todo el frame)
    h, w = frame.shape[:2]
    rx1, ry1 = max(x1 - margen, 0), max(y1 - margen, 0)
    rx2, ry2 = min(x2 + margen, w), min(y2 + margen, h)
    roi = frame[ry1:ry2, rx1:rx2]
    capa = roi.copy()
    # Coordenadas del botón relativas a la región
    p1, p2 = (x1 - rx1, y1 - ry1), (x2 - rx1, y2 - ry1)

    # 1) Sombra: mismo rectángulo desplazado 3 px hacia abajo, mezclado con poca opacidad
    sombra = roi.copy()
    _rect_redondeado(sombra, (p1[0], p1[1] + 3), (p2[0], p2[1] + 3), COLOR_SOMBRA, RADIO_BOTON)
    cv2.addWeighted(sombra, 0.35, roi, 0.65, 0, roi)
    capa = roi.copy()

    # 2) Fondo según el estado (activo > hover > inactivo)
    if activo:
        color_bg, color_txt = COLOR_BOTON_ACTIVO, COLOR_TEXTO_ACTIVO
    elif hover:
        color_bg, color_txt = COLOR_BOTON_HOVER, COLOR_TEXTO
    else:
        color_bg, color_txt = COLOR_BOTON_INACTIVO, COLOR_TEXTO
    _rect_redondeado(capa, p1, p2, color_bg, RADIO_BOTON)
    cv2.addWeighted(capa, OPACIDAD_BOTON, roi, 1 - OPACIDAD_BOTON, 0, roi)

    # 3) Borde fino: acento si hay hover (feedback al acercar el dedo), gris sutil si no
    color_borde = COLOR_BOTON_ACTIVO if (hover or activo) else COLOR_BORDER
    _rect_redondeado(roi, p1, p2, color_borde, RADIO_BOTON, 1)

    # 4) Texto centrado en el botón
    fuente, escala, grosor = cv2.FONT_HERSHEY_DUPLEX, ESCALA_TEXTO, 1
    (tw, th), _ = cv2.getTextSize(label, fuente, escala, grosor)
    tx = p1[0] + ((p2[0] - p1[0]) - tw) // 2
    ty = p1[1] + ((p2[1] - p1[1]) + th) // 2
    cv2.putText(roi, label, (tx, ty), fuente, escala, color_txt, grosor, cv2.LINE_AA)

def renderizar_ui(frame, buttons, selected_mask_idx, show_debug_lines, finger_tip):
    """Dibuja los botones de la interfaz y el puntero táctil del dedo."""
    for btn in buttons:
        x1, y1, x2, y2 = btn["rect"]
        is_active = (btn["action"] == "SELECT_MASK" and btn["val"] == selected_mask_idx) or \
                    (btn["action"] == "TOGGLE_DEBUG" and show_debug_lines)
        # Hover: la punta del dedo está dentro del botón
        is_hover = bool(finger_tip) and x1 <= finger_tip[0] <= x2 and y1 <= finger_tip[1] <= y2

        _dibujar_boton(frame, btn["rect"], btn["label"], is_active, is_hover)

    # Puntero del dedo: punto blanco central con aro del color de acento
    if finger_tip:
        cv2.circle(frame, finger_tip, 14, COLOR_FINGER, 2, cv2.LINE_AA)
        cv2.circle(frame, finger_tip, 5, (255, 255, 255), -1, cv2.LINE_AA)

    return frame

def _dibujar_panel(frame, x1, y1, x2, y2):
    """Fondo translúcido redondeado (mismo estilo que los botones) para los indicadores."""
    roi = frame[y1:y2, x1:x2]
    capa = roi.copy()
    _rect_redondeado(capa, (0, 0), (x2 - x1 - 1, y2 - y1 - 1), COLOR_BOTON_INACTIVO, RADIO_BOTON)
    cv2.addWeighted(capa, OPACIDAD_BOTON, roi, 1 - OPACIDAD_BOTON, 0, roi)
    _rect_redondeado(roi, (0, 0), (x2 - x1 - 1, y2 - y1 - 1), COLOR_BORDER, RADIO_BOTON, 1)

def _texto_en_panel(frame, texto, x1, y1, x2, y2, color=COLOR_TEXTO):
    """Escribe el texto centrado dentro de un panel."""
    fuente, escala, grosor = cv2.FONT_HERSHEY_DUPLEX, ESCALA_TEXTO, 1
    (tw, th), _ = cv2.getTextSize(texto, fuente, escala, grosor)
    cv2.putText(frame, texto, (x1 + ((x2 - x1) - tw) // 2, y1 + ((y2 - y1) + th) // 2),
                fuente, escala, color, grosor, cv2.LINE_AA)

def renderizar_fps(frame, fps):
    """Muestra los FPS (ya suavizados) abajo a la izquierda."""
    h = frame.shape[0]
    x1, y2 = MARGEN_PANEL, h - MARGEN_PANEL
    x2, y1 = x1 + 125, y2 - 42
    _dibujar_panel(frame, x1, y1, x2, y2)
    _texto_en_panel(frame, f"{fps:.0f} FPS", x1, y1, x2, y2)
    return frame

def renderizar_indicador_seguridad(frame, paso_actual, secuencia, colores):
    """Una bola por paso de la secuencia, abajo en el centro: llena (color del paso) si ya se
    acertó, hueca si falta, y con aro blanco la que toca ahora."""
    h, w = frame.shape[:2]
    n, sep, radio = len(secuencia), 44, 14
    ancho, alto = n * sep + 14, 48
    x1 = (w - ancho) // 2
    y2 = h - MARGEN_PANEL
    y1 = y2 - alto
    _dibujar_panel(frame, x1, y1, x1 + ancho, y2)

    cy = y1 + alto // 2
    for i, nombre in enumerate(secuencia):
        cx = x1 + 7 + sep // 2 + i * sep
        if i < paso_actual:
            cv2.circle(frame, (cx, cy), radio, colores[nombre], -1, cv2.LINE_AA)
        else:
            cv2.circle(frame, (cx, cy), radio, COLOR_BORDER, 2, cv2.LINE_AA)
        if i == paso_actual:
            cv2.circle(frame, (cx, cy), radio + 5, COLOR_TEXTO, 2, cv2.LINE_AA)
    return frame

def renderizar_rec(frame, segundos):
    """Indicador de grabación abajo a la derecha: punto rojo parpadeante y tiempo grabado."""
    h, w = frame.shape[:2]
    x2, y2 = w - MARGEN_PANEL, h - MARGEN_PANEL
    x1, y1 = x2 - 150, y2 - 42
    _dibujar_panel(frame, x1, y1, x2, y2)
    if int(time.time() * 2) % 2 == 0:  # parpadea 1 vez por segundo
        cv2.circle(frame, (x1 + 22, (y1 + y2) // 2), 7, (0, 0, 255), -1, cv2.LINE_AA)
    minutos, seg = divmod(int(segundos), 60)
    _texto_en_panel(frame, f"REC {minutos:02d}:{seg:02d}", x1 + 34, y1, x2, y2)
    return frame

def renderizar_capa_debug(frame, bbox_face, eye_l, eye_r, mouth):
    """Dibuja la superposición de líneas de tracking facial y cajas de debug."""
    if bbox_face:
        bx, by, bw, bh = bbox_face
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), COLOR_DEBUG_FACE, 2)
    
    if eye_l and eye_r and mouth:
        overlay = frame.copy()
        cv2.line(overlay, eye_l, eye_r, COLOR_DEBUG_LINES, 3)
        cv2.line(overlay, eye_l, mouth, (0, 255, 255), 2)
        cv2.line(overlay, eye_r, mouth, (0, 255, 255), 2)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    return frame