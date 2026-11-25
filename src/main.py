import cv2
import numpy as np
import mediapipe as mp
from sistema_seguridad import SistemaSeguridad, SECUENCIA_OBJETIVO, COLOR_TEXTO
import interfaz as ui
import os
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARAMS_PATH = os.path.join(SCRIPT_DIR, "../data/parametros_camara.npz")
CAMERA_ID = 0
CARPETA_GRABACIONES = os.path.join(SCRIPT_DIR, "../grabaciones")
ALPHA_FPS = 0.1  # peso de la medida nueva en la media móvil de FPS (0.1 -> ~10 fotogramas)

MASKS_DATA = [
    {"path": os.path.join(SCRIPT_DIR, "../assets/mask_1.png"), "name": "Perro",
     "eye_left": (330, 415), "eye_right": (670, 415), "mouth": (500, 670)},     # 1000x860
    {"path": os.path.join(SCRIPT_DIR, "../assets/mask_2.png"), "name": "Noel",
     "eye_left": (350, 500), "eye_right": (650, 500), "mouth": (500, 725)},     # 1000x1220
    {"path": os.path.join(SCRIPT_DIR, "../assets/mask_3.png"), "name": "Gafas",
     "eye_left": (300, 260), "eye_right": (700, 260), "mouth": (500, 560)},     # 1000x520 (la boca cae fuera del PNG: no importa para la matriz)
    {"path": os.path.join(SCRIPT_DIR, "../assets/mask_4.png"), "name": "M. Jackson",
     "eye_left": (330, 620), "eye_right": (670, 620), "mouth": (500, 875)},     # 1000x1300
    {"path": os.path.join(SCRIPT_DIR, "../assets/mask_5.png"), "name": "Einstein",
     "eye_left": (330, 620), "eye_right": (670, 620), "mouth": (500, 875)},     # 1000x1300
]
loaded_masks = []
for m in MASKS_DATA:
    img = cv2.imread(m["path"], cv2.IMREAD_UNCHANGED)
    if img is not None:
        if img.shape[2] == 3:
            b, g, r = cv2.split(img)
            alpha = np.ones(b.shape, dtype=b.dtype) * 255
            img = cv2.merge((b, g, r, alpha))
        loaded_masks.append({"img": img,
                             # orden fijo: ojo izq., ojo der., boca (el mismo que pts_dst en aplicar_mascara_afin)
                             "pts_png": np.float32([m["eye_left"], m["eye_right"], m["mouth"]]),
                             "name": m["name"]})

def aplicar_mascara_afin(frame, mask_info, eye_left_frame, eye_right_frame, mouth_frame):
    pts_src = mask_info["pts_png"]
    pts_dst = np.float32([eye_left_frame, eye_right_frame, mouth_frame])
    # Triangulo degenerado (puntos casi alineados): la matriz saldria inestable, se omite la mascara
    (x1, y1), (x2, y2), (x3, y3) = pts_dst
    if abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)) < 100: return frame
    M = cv2.getAffineTransform(pts_src, pts_dst)
    h_f, w_f = frame.shape[:2]
    warped_mask = cv2.warpAffine(mask_info["img"], M, (w_f, h_f), flags=cv2.INTER_LINEAR, borderValue=(0,0,0,0))
    alpha = (warped_mask[:, :, 3] / 255.0)[:, :, np.newaxis]
    frame[:h_f, :w_f] = (alpha * warped_mask[:, :, :3] + (1.0 - alpha) * frame[:h_f, :w_f]).astype(np.uint8)
    return frame

def cargar_mapas_correccion():
    if not os.path.exists(PARAMS_PATH):
        print("[AVISO] No hay parámetros de calibración (data/parametros_camara.npz). "
              "Se usa la cámara sin calibrar. Para calibrarla: python src/calibracion_camara.py")
        return None, None, None
    datos = np.load(PARAMS_PATH)
    mtx, dist = datos["mtx"], datos["dist"]
    size = tuple(int(v) for v in datos["size"])
    map1, map2 = cv2.initUndistortRectifyMap(mtx, dist, np.eye(3), mtx, size, cv2.CV_16SC2)
    return map1, map2, size

def main():
    cap = cv2.VideoCapture(CAMERA_ID, cv2.CAP_DSHOW)
    seguridad = SistemaSeguridad()

    map1, map2, size = cargar_mapas_correccion()
    corregir = map1 is not None
    if corregir:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    
    mp_face_mesh = mp.solutions.face_mesh
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils

    selected_mask_idx = 0
    show_debug_lines = True
    last_touch_time = 0.0

    fps = 0.0
    t_prev = time.perf_counter()
    writer = None
    t_rec = 0.0

    with mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True) as face_mesh, \
         mp_hands.Hands(max_num_hands=1) as hands:

        while True:
            success, frame = cap.read()
            if not success: break

            # FPS reales entre fotogramas, suavizados: fps = a*nuevo + (1-a)*anterior
            t_ahora = time.perf_counter()
            dt, t_prev = t_ahora - t_prev, t_ahora
            if dt > 0:
                fps = 1.0 / dt if fps == 0.0 else ALPHA_FPS * (1.0 / dt) + (1.0 - ALPHA_FPS) * fps

            if corregir and frame.shape[1::-1] != size:
                print(f"[AVISO] La cámara da {frame.shape[1::-1]} y la calibración es de {size}: "
                      "se desactiva la corrección de distorsión.")
                corregir = False
            if corregir:
                frame = cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR)

            frame = cv2.flip(frame, 1)
            h_frame, w_frame = frame.shape[:2]

            if seguridad.bloqueado:
                frame = seguridad.procesar_frame(frame)
            else:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # 1. Obtenemos botones desde el módulo UI
                buttons = ui.obtener_geometria_botones(w_frame, loaded_masks, show_debug_lines)

                # 2. Extracción de coordenadas de la mano
                hand_res = hands.process(rgb_frame)
                finger_tip = None
                if hand_res.multi_hand_landmarks:
                    for hand_landmarks in hand_res.multi_hand_landmarks:
                        if show_debug_lines:
                            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                        ix = int(hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP].x * w_frame)
                        iy = int(hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP].y * h_frame)
                        finger_tip = (ix, iy)

                # 3. Procesar toques en UI mediante interfaz.py
                selected_mask_idx, show_debug_lines, last_touch_time = ui.procesar_interaccion_botones(
                    finger_tip, buttons, selected_mask_idx, show_debug_lines, last_touch_time
                )

                # 4. Processing Facial y aplicación de la máscara
                face_res = face_mesh.process(rgb_frame)
                if face_res.multi_face_landmarks:
                    for face_landmarks in face_res.multi_face_landmarks:
                        pt_l = face_landmarks.landmark[33]
                        pt_r = face_landmarks.landmark[263]
                        pt_m = face_landmarks.landmark[13]
                        eye_l = (int(pt_l.x * w_frame), int(pt_l.y * h_frame))
                        eye_r = (int(pt_r.x * w_frame), int(pt_r.y * h_frame))
                        mouth = (int(pt_m.x * w_frame), int(pt_m.y * h_frame))
                        
                        xs = [int(lm.x * w_frame) for lm in face_landmarks.landmark]
                        ys = [int(lm.y * h_frame) for lm in face_landmarks.landmark]
                        bbox_face = (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))

                        if len(loaded_masks) > 0 and 0 <= selected_mask_idx < len(loaded_masks):
                            frame = aplicar_mascara_afin(frame, loaded_masks[selected_mask_idx], eye_l, eye_r, mouth)

                        # Renderizado del modo debug facial mediante interfaz.py
                        if show_debug_lines:
                            frame = ui.renderizar_capa_debug(frame, bbox_face, eye_l, eye_r, mouth)

                # 5. Renderizado final de botones y cursor táctil mediante interfaz.py
                frame = ui.renderizar_ui(frame, buttons, selected_mask_idx, show_debug_lines, finger_tip)

            frame = ui.renderizar_fps(frame, fps)
            if seguridad.bloqueado:
                frame = ui.renderizar_indicador_seguridad(frame, seguridad.paso_actual, SECUENCIA_OBJETIVO, COLOR_TEXTO)

            # Grabación: se escribe antes de dibujar el indicador REC para que no aparezca en el vídeo
            if writer is not None:
                writer.write(frame)
                frame = ui.renderizar_rec(frame, time.time() - t_rec)

            cv2.imshow('Proyecto Final', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'): break
            elif key == ord('r') and writer is None:    # empezar a grabar
                os.makedirs(CARPETA_GRABACIONES, exist_ok=True)
                ruta = os.path.join(CARPETA_GRABACIONES, time.strftime("grabacion_%Y%m%d_%H%M%S.mp4"))
                # El archivo guarda un FPS fijo: se usa el FPS suavizado de este momento (mínimo 5)
                writer = cv2.VideoWriter(ruta, cv2.VideoWriter_fourcc(*'mp4v'), max(fps, 5.0), (w_frame, h_frame))
                if writer.isOpened():
                    t_rec = time.time()
                    print(f"[REC] Grabando en {ruta}")
                else:
                    print("[AVISO] No se pudo iniciar la grabación.")
                    writer = None
            elif key == ord('s') and writer is not None:  # parar de grabar
                writer.release()
                writer = None
                print("[REC] Grabación guardada.")

    if writer is not None:  # si se sale con q grabando, hay que cerrar el archivo
        writer.release()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()