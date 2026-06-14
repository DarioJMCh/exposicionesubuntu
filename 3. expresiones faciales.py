# Deteccion de expresiones faciales en tiempo real con Intel RealSense D435
# Usa DeepFace + OpenCV + profundidad de la D435

import os
os.environ["QT_QPA_PLATFORM"] = "xcb"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2
import time
import numpy as np
import pyrealsense2 as rs
from datetime import datetime
from deepface import DeepFace


# ============================================================
# CONFIGURACION GENERAL
# ============================================================

WIDTH = 640
HEIGHT = 480
FPS = 30

MIN_DEPTH = 0.20
MAX_DEPTH = 5.00

WINDOW_NAME = "EXPO D435 - EXPRESIONES FACIALES"

ANALYSIS_INTERVAL = 8   # analiza emocion cada N frames
FACE_SCALE = 1.15       # margen alrededor del rostro

fullscreen = False
show_help = True
enable_analysis = True

# Colores BGR
COLOR_GREEN = (0, 255, 0)
COLOR_YELLOW = (0, 255, 255)
COLOR_RED = (0, 0, 255)
COLOR_WHITE = (255, 255, 255)
COLOR_BLACK = (0, 0, 0)
COLOR_CYAN = (255, 255, 0)
COLOR_BLUE = (255, 120, 0)
COLOR_MAGENTA = (255, 0, 255)
COLOR_GRAY = (80, 80, 80)
COLOR_DARK = (12, 12, 12)


# ============================================================
# TRADUCCION DE EMOCIONES
# ============================================================

EMOTION_ES = {
    "angry": "Enojado",
    "disgust": "Disgusto",
    "fear": "Miedo",
    "happy": "Feliz / Alegre",
    "sad": "Triste",
    "surprise": "Sorprendido",
    "neutral": "Neutral"
}

EMOTION_COLOR = {
    "angry": COLOR_RED,
    "disgust": (0, 120, 255),
    "fear": COLOR_MAGENTA,
    "happy": COLOR_GREEN,
    "sad": COLOR_BLUE,
    "surprise": COLOR_YELLOW,
    "neutral": COLOR_WHITE
}


# ============================================================
# FUNCIONES AUXILIARES
# ============================================================

def draw_text_with_background(img, text, org, scale=0.6, color=COLOR_WHITE, bg=COLOR_BLACK, thickness=2):
    x, y = org
    font = cv2.FONT_HERSHEY_SIMPLEX

    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)

    cv2.rectangle(
        img,
        (x - 5, y - th - 7),
        (x + tw + 5, y + baseline + 5),
        bg,
        -1
    )

    cv2.putText(
        img,
        text,
        (x, y),
        font,
        scale,
        color,
        thickness,
        cv2.LINE_AA
    )


def get_valid_depth_values(depth_meters):
    valid = depth_meters[
        (depth_meters > MIN_DEPTH) &
        (depth_meters < MAX_DEPTH) &
        np.isfinite(depth_meters)
    ]
    return valid


def get_distance_from_point(depth_meters, x, y, radius=10):
    h, w = depth_meters.shape

    x = int(max(0, min(x, w - 1)))
    y = int(max(0, min(y, h - 1)))

    x1 = max(0, x - radius)
    y1 = max(0, y - radius)
    x2 = min(w, x + radius)
    y2 = min(h, y + radius)

    roi = depth_meters[y1:y2, x1:x2]
    valid = get_valid_depth_values(roi)

    if valid.size == 0:
        return 0.0

    return float(np.median(valid))


def expand_face_box(x, y, w, h, img_w, img_h, scale=1.15):
    cx = x + w / 2
    cy = y + h / 2

    nw = w * scale
    nh = h * scale

    x1 = int(max(0, cx - nw / 2))
    y1 = int(max(0, cy - nh / 2))
    x2 = int(min(img_w - 1, cx + nw / 2))
    y2 = int(min(img_h - 1, cy + nh / 2))

    return x1, y1, x2, y2


def get_largest_face(faces):
    if len(faces) == 0:
        return None

    largest = None
    largest_area = 0

    for (x, y, w, h) in faces:
        area = w * h

        if area > largest_area:
            largest_area = area
            largest = (x, y, w, h)

    return largest


def analyze_emotion(face_img):
    try:
        result = DeepFace.analyze(
            img_path=face_img,
            actions=["emotion"],
            enforce_detection=False,
            detector_backend="opencv",
            silent=True
        )

        if isinstance(result, list):
            result = result[0]

        emotions = result.get("emotion", {})
        dominant = result.get("dominant_emotion", "neutral")

        return dominant, emotions

    except Exception as e:
        print("Error analizando emocion:", e)
        return "neutral", {}


def draw_emotion_bars(panel, emotions, dominant):
    if not emotions:
        draw_text_with_background(
            panel,
            "Sin datos de expresion",
            (35, 170),
            scale=0.65,
            color=COLOR_YELLOW
        )
        return

    y = 160

    # Orden visual fijo
    order = ["happy", "neutral", "sad", "angry", "surprise", "fear", "disgust"]

    for emo in order:
        value = float(emotions.get(emo, 0.0))
        value = max(0.0, min(value, 100.0))

        label = EMOTION_ES.get(emo, emo)
        col = EMOTION_COLOR.get(emo, COLOR_WHITE)

        if emo == dominant:
            label = "> " + label

        draw_text_with_background(
            panel,
            f"{label}",
            (35, y),
            scale=0.48,
            color=col,
            bg=(20, 20, 20),
            thickness=1
        )

        bar_x = 200
        bar_y = y - 15
        bar_w = 220
        bar_h = 15

        cv2.rectangle(panel, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (40, 40, 40), -1)

        filled = int((value / 100.0) * bar_w)
        cv2.rectangle(panel, (bar_x, bar_y), (bar_x + filled, bar_y + bar_h), col, -1)

        cv2.rectangle(panel, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), COLOR_WHITE, 1)

        cv2.putText(
            panel,
            f"{value:.1f}%",
            (bar_x + bar_w + 10, y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            COLOR_WHITE,
            1,
            cv2.LINE_AA
        )

        y += 42


def draw_expression_panel(dominant, emotions, face_distance, face_detected, fps_value):
    panel = np.zeros((HEIGHT, 520, 3), dtype=np.uint8)
    panel[:] = COLOR_DARK

    draw_text_with_background(
        panel,
        "ANALISIS DE EXPRESION FACIAL",
        (25, 40),
        scale=0.70,
        color=COLOR_CYAN
    )

    draw_text_with_background(
        panel,
        "Estimacion visual, no estado emocional real",
        (25, 75),
        scale=0.48,
        color=COLOR_YELLOW
    )

    if not face_detected:
        draw_text_with_background(
            panel,
            "Rostro: no detectado",
            (35, 125),
            scale=0.65,
            color=COLOR_RED
        )

        draw_text_with_background(
            panel,
            f"FPS: {fps_value:.1f}",
            (35, HEIGHT - 35),
            scale=0.55,
            color=COLOR_GREEN
        )

        return panel

    dom_es = EMOTION_ES.get(dominant, dominant)
    dom_col = EMOTION_COLOR.get(dominant, COLOR_WHITE)

    draw_text_with_background(
        panel,
        f"Expresion dominante: {dom_es}",
        (35, 125),
        scale=0.65,
        color=dom_col
    )

    if face_distance > 0:
        draw_text_with_background(
            panel,
            f"Distancia rostro: {face_distance:.2f} m",
            (35, HEIGHT - 70),
            scale=0.55,
            color=COLOR_CYAN
        )
    else:
        draw_text_with_background(
            panel,
            "Distancia rostro: sin lectura",
            (35, HEIGHT - 70),
            scale=0.55,
            color=COLOR_YELLOW
        )

    draw_text_with_background(
        panel,
        f"FPS: {fps_value:.1f}",
        (35, HEIGHT - 35),
        scale=0.55,
        color=COLOR_GREEN
    )

    draw_emotion_bars(panel, emotions, dominant)

    return panel


def draw_help_panel(img):
    if not show_help:
        return

    h, w = img.shape[:2]

    overlay = img.copy()
    cv2.rectangle(overlay, (10, h - 120), (630, h - 10), COLOR_BLACK, -1)
    img[:] = cv2.addWeighted(overlay, 0.62, img, 0.38, 0)

    lines = [
        "TECLAS: A=analisis ON/OFF | H=ayuda",
        "F=pantalla completa | S=captura | Q=salir"
    ]

    y = h - 80

    for line in lines:
        draw_text_with_background(
            img,
            line,
            (25, y),
            scale=0.52,
            color=COLOR_WHITE
        )
        y += 35


# ============================================================
# INICIAR REALSENSE
# ============================================================

pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, FPS)
config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)

try:
    profile = pipeline.start(config)
except Exception as e:
    print("ERROR: No se pudo iniciar la Intel RealSense D435.")
    print("Verifica conexion USB 3.0 y que no este abierta en realsense-viewer.")
    print(e)
    raise SystemExit

align = rs.align(rs.stream.color)

depth_sensor = profile.get_device().first_depth_sensor()
depth_scale = depth_sensor.get_depth_scale()

spatial = rs.spatial_filter()
temporal = rs.temporal_filter()
hole_filling = rs.hole_filling_filter()

# Detector de rostros OpenCV
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

if face_cascade.empty():
    print("ERROR: No se pudo cargar el detector Haar Cascade de OpenCV.")
    pipeline.stop()
    raise SystemExit

print("==============================================")
print(" RealSense D435 - Expresiones Faciales")
print("==============================================")
print(f"Escala de profundidad: {depth_scale}")
print("Emociones estimadas:")
print("  happy -> Feliz / Alegre")
print("  sad -> Triste")
print("  angry -> Enojado")
print("  surprise -> Sorprendido")
print("  fear -> Miedo")
print("  disgust -> Disgusto")
print("  neutral -> Neutral")
print("==============================================")
print("Teclas:")
print("  A : activar/desactivar analisis")
print("  H : mostrar/ocultar ayuda")
print("  F : pantalla completa")
print("  S : guardar captura")
print("  Q : salir")
print("==============================================")

cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)


# ============================================================
# VARIABLES DEL BUCLE
# ============================================================

frame_counter = 0
prev_time = time.time()
fps_display = 0.0

last_dominant = "neutral"
last_emotions = {}
last_face_box = None
last_face_distance = 0.0


# ============================================================
# BUCLE PRINCIPAL
# ============================================================

try:
    while True:
        frame_counter += 1

        frames = pipeline.wait_for_frames()
        aligned_frames = align.process(frames)

        depth_frame_original = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()

        if not depth_frame_original or not color_frame:
            continue

        # Filtros de profundidad
        filtered_depth = spatial.process(depth_frame_original)
        filtered_depth = temporal.process(filtered_depth)
        filtered_depth = hole_filling.process(filtered_depth)

        depth_frame = filtered_depth.as_depth_frame()

        if not depth_frame:
            continue

        color_image = np.asanyarray(color_frame.get_data())
        depth_image = np.asanyarray(depth_frame.get_data())
        depth_meters = depth_image * depth_scale

        display = color_image.copy()

        gray = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.15,
            minNeighbors=5,
            minSize=(80, 80)
        )

        largest_face = get_largest_face(faces)

        face_detected = largest_face is not None

        if largest_face is not None:
            x, y, w, h = largest_face
            img_h, img_w = color_image.shape[:2]

            x1, y1, x2, y2 = expand_face_box(
                x,
                y,
                w,
                h,
                img_w,
                img_h,
                scale=FACE_SCALE
            )

            face_cx = int((x1 + x2) / 2)
            face_cy = int((y1 + y2) / 2)

            face_distance = get_distance_from_point(
                depth_meters,
                face_cx,
                face_cy,
                radius=14
            )

            if face_distance > 0:
                last_face_distance = face_distance

            last_face_box = (x1, y1, x2, y2)

            # Analizar cada N frames para que sea fluido
            if enable_analysis and frame_counter % ANALYSIS_INTERVAL == 0:
                face_crop = color_image[y1:y2, x1:x2]

                if face_crop.size > 0:
                    dominant, emotions = analyze_emotion(face_crop)

                    if dominant:
                        last_dominant = dominant

                    if emotions:
                        last_emotions = emotions

        else:
            last_face_box = None

        # ====================================================
        # DIBUJAR EN CAMARA
        # ====================================================

        overlay = display.copy()
        cv2.rectangle(overlay, (10, 10), (630, 145), COLOR_BLACK, -1)
        display = cv2.addWeighted(overlay, 0.58, display, 0.42, 0)

        draw_text_with_background(
            display,
            "EXPO D435 - EXPRESIONES FACIALES",
            (25, 40),
            scale=0.72,
            color=COLOR_WHITE
        )

        status = "ON" if enable_analysis else "OFF"

        draw_text_with_background(
            display,
            f"Analisis [A]: {status}",
            (25, 75),
            scale=0.60,
            color=COLOR_CYAN
        )

        if face_detected:
            dom_es = EMOTION_ES.get(last_dominant, last_dominant)
            dom_col = EMOTION_COLOR.get(last_dominant, COLOR_WHITE)

            draw_text_with_background(
                display,
                f"Expresion: {dom_es}",
                (25, 110),
                scale=0.65,
                color=dom_col
            )
        else:
            draw_text_with_background(
                display,
                "Rostro: no detectado",
                (25, 110),
                scale=0.65,
                color=COLOR_YELLOW
            )

        if last_face_box is not None:
            x1, y1, x2, y2 = last_face_box
            col = EMOTION_COLOR.get(last_dominant, COLOR_WHITE)

            cv2.rectangle(
                display,
                (x1, y1),
                (x2, y2),
                col,
                3
            )

            face_label = EMOTION_ES.get(last_dominant, last_dominant)

            if last_face_distance > 0:
                face_label += f" | {last_face_distance:.2f} m"

            draw_text_with_background(
                display,
                face_label,
                (x1, max(165, y1 - 10)),
                scale=0.60,
                color=col
            )

            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            cv2.circle(display, (cx, cy), 5, col, -1)

        draw_help_panel(display)

        # ====================================================
        # FPS
        # ====================================================

        now = time.time()
        dt = now - prev_time
        prev_time = now

        if dt > 0:
            fps_display = 0.90 * fps_display + 0.10 * (1.0 / dt)

        # ====================================================
        # PANEL DE EMOCIONES
        # ====================================================

        emotion_panel = draw_expression_panel(
            last_dominant,
            last_emotions,
            last_face_distance,
            face_detected,
            fps_display
        )

        combined = np.hstack((display, emotion_panel))

        cv2.imshow(WINDOW_NAME, combined)

        # ====================================================
        # TECLAS
        # ====================================================

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == 27:
            break

        elif key == ord("a"):
            enable_analysis = not enable_analysis
            print(f"Analisis facial: {'ON' if enable_analysis else 'OFF'}")

        elif key == ord("h"):
            show_help = not show_help
            print(f"Ayuda: {'ON' if show_help else 'OFF'}")

        elif key == ord("f"):
            fullscreen = not fullscreen

            if fullscreen:
                cv2.setWindowProperty(
                    WINDOW_NAME,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN
                )
            else:
                cv2.setWindowProperty(
                    WINDOW_NAME,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_NORMAL
                )

        elif key == ord("s"):
            filename = f"captura_expresion_facial_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(filename, combined)
            print(f"Captura guardada: {filename}")

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
    print("Programa finalizado correctamente.")