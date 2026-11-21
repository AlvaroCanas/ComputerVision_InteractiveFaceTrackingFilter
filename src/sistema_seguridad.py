import cv2
import numpy as np
import time

COLOR_RANGES = {
    "ROJO": [((0, 120, 70), (4, 255, 255)), ((174, 120, 70), (180, 255, 255))],
    "VERDE": [((45, 50, 50), (75, 255, 255))],
    "AZUL": [((100, 120, 50), (130, 255, 255))]
}
SECUENCIA_OBJETIVO = ["ROJO", "VERDE", "AZUL"]
COLOR_TEXTO = {"ROJO": (60, 60, 255), "VERDE": (80, 255, 80), "AZUL": (255, 150, 50)}  # BGR

# Criterios para aceptar un contorno
AREA_MIN = 40000
DEBUG_DETECCION = True   # dibuja el área de cada candidato para ajustar AREA_MIN

# Estabilidad temporal y tiempos
FRAMES_CONFIRMACION = 5  # frames seguidos viendo el mismo color para aceptarlo
FRAMES_RETIRADA = 5      # frames seguidos sin ninguna bola para dar por retirada
TIMEOUT_S = 5.0          # segundos máx. esperando un color tras el primero
DURACION_MENSAJE_S = 1.5 # tiempo que se muestra el mensaje de error

class SistemaSeguridad:
    def __init__(self):
        self.paso_actual = 0
        self.bloqueado = True
        # Estados mientras está bloqueado: ESPERANDO -> CONFIRMANDO -> RETIRADA -> ESPERANDO ...
        self.estado = "ESPERANDO"
        self.color_candidato = None
        self.contador = 0                  # frames seguidos (confirmando o sin deteccion)
        self.t_espera = time.monotonic()   # instante en que se empezó a esperar el color actual
        self.mensaje_error = ""
        self.t_error = -DURACION_MENSAJE_S

    @staticmethod
    def _texto_centrado(frame, texto, y, escala, color, grosor):
        """Escribe el texto centrado horizontalmente; y es la línea base."""
        (w, _), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, escala, grosor)
        x = (frame.shape[1] - w) // 2
        cv2.putText(frame, texto, (x, y), cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor)

    def _reiniciar(self, motivo):
        """Vuelve al primer color y deja un mensaje visible un momento."""
        self.paso_actual = 0
        self.mensaje_error = motivo
        self.t_error = time.monotonic()

    def _detectar_bola(self, frame_hsv, color, frame_bgr=None):
        """Devuelve (area, bbox) de la bola válida más grande de ese color, o None."""
        mask = None
        for (lower, upper) in COLOR_RANGES[color]:
            m = cv2.inRange(frame_hsv, np.array(lower), np.array(upper))
            mask = m if mask is None else cv2.bitwise_or(mask, m)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mejor = None
        for c in contours:
            area = cv2.contourArea(c)
            if DEBUG_DETECCION and frame_bgr is not None and area > 300:
                x, y, _, _ = cv2.boundingRect(c)
                cv2.drawContours(frame_bgr, [c], -1, (0, 255, 255), 1)
                cv2.putText(frame_bgr, f"{color[0]} a={int(area)}", (x, y + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            if area < AREA_MIN:
                continue
            if mejor is None or area > mejor[0]:
                mejor = (area, cv2.boundingRect(c))
        return mejor

    def procesar_frame(self, frame_bgr):
        # Si ya se ha superado la secuencia o el sistema está desbloqueado, retornar directamente
        if not self.bloqueado or self.paso_actual >= len(SECUENCIA_OBJETIVO):
            self.bloqueado = False
            return frame_bgr

        frame_hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        target_color = SECUENCIA_OBJETIVO[self.paso_actual]

        # Se buscan los 3 colores a la vez, si hay varios a la vez, manda el de mayor área
        detecciones = {}
        for color in COLOR_RANGES:
            d = self._detectar_bola(frame_hsv, color, frame_bgr)
            if d is not None:
                detecciones[color] = d
        color_visto = max(detecciones, key=lambda c: detecciones[c][0]) if detecciones else None

        if color_visto is not None:
            x, y, w, h = detecciones[color_visto][1]
            color_bgr = (0, 0, 255) if color_visto == "ROJO" else (0, 255, 0) if color_visto == "VERDE" else (255, 0, 0)
            cv2.rectangle(frame_bgr, (x, y), (x+w, y+h), color_bgr, 3)
            cv2.putText(frame_bgr, color_visto, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_bgr, 2)

        # Máquina de estados
        ahora = time.monotonic()
        if self.estado == "ESPERANDO":
            # Timeout: tras el primer color, si tardas demasiado se vuelve al primero
            if self.paso_actual > 0 and ahora - self.t_espera > TIMEOUT_S:
                self._reiniciar("TIEMPO AGOTADO")
            elif color_visto is not None:
                self.estado = "CONFIRMANDO"
                self.color_candidato = color_visto
                self.contador = 1

        elif self.estado == "CONFIRMANDO":
            if color_visto != self.color_candidato:
                self.estado = "ESPERANDO"        # no era estable: se descarta
            else:
                self.contador += 1
                if self.contador >= FRAMES_CONFIRMACION:
                    if self.color_candidato == target_color:
                        self.paso_actual += 1
                        if self.paso_actual >= len(SECUENCIA_OBJETIVO):
                            self.bloqueado = False
                            return frame_bgr
                    else:
                        self._reiniciar(f"{self.color_candidato} INCORRECTO")
                    # Haya sido acierto o fallo, hay que retirar la bola antes de seguir
                    self.estado = "RETIRADA"
                    self.contador = 0

        elif self.estado == "RETIRADA":
            if color_visto is None:
                self.contador += 1
                if self.contador >= FRAMES_RETIRADA:
                    self.estado = "ESPERANDO"
                    self.t_espera = ahora        # el timeout cuenta desde aquí
                    self.contador = 0
            else:
                self.contador = 0

        # Dibujar interfaz de bloqueo si continúa bloqueado
        if self.bloqueado:
            cv2.rectangle(frame_bgr, (0, 0), (frame_bgr.shape[1], 80), (30, 30, 30), -1)
            if ahora - self.t_error < DURACION_MENSAJE_S:
                msg, color_msg = self.mensaje_error, (0, 0, 255)            # fallo o timeout: rojo
            elif self.estado == "RETIRADA":
                msg, color_msg = "RETIRE LA BOLA", (255, 255, 255)          # blanco
            else:
                objetivo = SECUENCIA_OBJETIVO[self.paso_actual]
                msg, color_msg = f"ESPERANDO {objetivo}", COLOR_TEXTO[objetivo]  # del color pedido
            self._texto_centrado(frame_bgr, msg, 42, 1.0, color_msg, 2)
            self._texto_centrado(frame_bgr, f"Progreso: {self.paso_actual}/{len(SECUENCIA_OBJETIVO)}",
                                 68, 0.6, (255, 255, 255), 1)

        return frame_bgr
