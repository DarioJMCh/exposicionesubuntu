# ============================================================
# RealSense D435 - Analisis Facial Profesional
# Edad | Genero | Emocion | Etnia | Heatmap | Distancia
# DeepFace + OpenCV + Intel RealSense
# ============================================================

import os
os.environ["QT_QPA_PLATFORM"] = "xcb"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import cv2
import time
import numpy as np
import pyrealsense2 as rs
from datetime import datetime
from deepface import DeepFace


# ============================================================
# CONFIGURACION GENERAL
# ============================================================

WIDTH        = 640
HEIGHT       = 480
FPS          = 30
MIN_DEPTH    = 0.20
MAX_DEPTH    = 5.00
WINDOW_NAME  = "D435 - Analisis Facial Pro"

ANALYSIS_INTERVAL = 10   # frames entre cada analisis DeepFace
FACE_SCALE        = 1.15 # expansion del bounding box

# Dimensiones del panel lateral
# PANEL_H debe ser mayor que HEIGHT para mostrar todas las secciones:
# header(58) + edad(130) + genero(200) + emociones(7*30+208=418) + etnias(6*26+race_top+44)
# Usamos canvas mas alto y luego recortamos al mostrar, o ampliamos la ventana.
PANEL_W = 580
PANEL_H = 900   # canvas interno alto; se escala al mostrar

# ---- Paleta principal (BGR) --------------------------------
C_BG       = (14, 16, 22)       # fondo oscuro azulado
C_BORDER   = (50, 55, 70)       # bordes sutiles
C_WHITE    = (230, 230, 230)
C_CYAN     = (210, 230, 0)      # acento principal
C_YELLOW   = (0, 210, 255)
C_GREEN    = (60, 210, 80)
C_RED      = (50, 50, 210)
C_BLUE     = (200, 100, 30)
C_MAGENTA  = (200, 40, 200)
C_ORANGE   = (0, 140, 255)
C_DARK2    = (22, 26, 36)       # fondo de cards
C_ACCENT   = (0, 180, 255)      # naranja acento secundario
C_TEAL     = (180, 200, 0)

# ---- Flags globales ----------------------------------------
fullscreen      = False
show_help       = True
enable_analysis = True
show_heatmap    = True


# ============================================================
# DICCIONARIOS DE TRADUCCION
# ============================================================

EMOTION_ES = {
    "angry":   "Enojado/a",
    "disgust": "Disgusto",
    "fear":    "Miedo",
    "happy":   "Feliz",
    "sad":     "Triste",
    "surprise":"Sorprendido/a",
    "neutral": "Neutral"
}

EMOTION_COLOR = {
    "angry":   C_RED,
    "disgust": C_ORANGE,
    "fear":    C_MAGENTA,
    "happy":   C_GREEN,
    "sad":     C_BLUE,
    "surprise":C_YELLOW,
    "neutral": C_WHITE
}

GENDER_ES = {
    "Man":   "Hombre",
    "Woman": "Mujer"
}

RACE_ES = {
    "asian":           "Asiatico/a",
    "white":           "Blanco/a",
    "black":           "Negro/a",
    "middle eastern":  "Medio Oriental",
    "latino hispanic": "Latino/Hispano",
    "indian":          "Indio/a"
}

RACE_COLOR = {
    "asian":           (200, 210, 60),
    "white":           (200, 200, 200),
    "black":           (80, 140, 220),
    "middle eastern":  (50, 180, 255),
    "latino hispanic": (60, 200, 140),
    "indian":          (80, 100, 240)
}


# ============================================================
# CLASE: BARRA ANIMADA CON INTERPOLACION
# ============================================================

class AnimatedBar:
    """Barra que interpola suavemente hacia el valor objetivo."""

    def __init__(self, smoothing=0.15):
        self.current = 0.0
        self.smoothing = smoothing

    def update(self, target):
        self.current += (target - self.current) * self.smoothing

    def value(self):
        return self.current


# Barras animadas por emocion
_anim_bars = {emo: AnimatedBar(smoothing=0.12) for emo in EMOTION_ES}
_anim_race = {race: AnimatedBar(smoothing=0.12) for race in RACE_ES}
_gender_bar_m = AnimatedBar(smoothing=0.15)
_gender_bar_w = AnimatedBar(smoothing=0.15)


# ============================================================
# FUNCIONES DE DIBUJO BASE
# ============================================================

def put_text(img, text, org, scale=0.55, color=C_WHITE, thickness=1, bold=False):
    font = cv2.FONT_HERSHEY_SIMPLEX
    th = thickness + (1 if bold else 0)
    cv2.putText(img, text, org, font, scale, color, th, cv2.LINE_AA)


def put_text_bg(img, text, org, scale=0.55, color=C_WHITE,
                bg=C_BG, thickness=1, pad=5):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(text, font, scale, thickness)
    x, y = org
    cv2.rectangle(img,
                  (x - pad, y - th - pad),
                  (x + tw + pad, y + base + pad),
                  bg, -1)
    cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def draw_rounded_rect(img, pt1, pt2, color, radius=8, thickness=-1):
    """Rectangulo con esquinas redondeadas."""
    x1, y1 = pt1
    x2, y2 = pt2
    r = min(radius, (x2 - x1) // 2, (y2 - y1) // 2)

    if thickness == -1:
        # Relleno
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        for cx, cy in [(x1+r, y1+r), (x2-r, y1+r), (x1+r, y2-r), (x2-r, y2-r)]:
            cv2.circle(img, (cx, cy), r, color, -1)
    else:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y1), color, thickness)
        cv2.rectangle(img, (x1 + r, y2), (x2 - r, y2), color, thickness)
        cv2.rectangle(img, (x1, y1 + r), (x1, y2 - r), color, thickness)
        cv2.rectangle(img, (x2, y1 + r), (x2, y2 - r), color, thickness)
        cv2.ellipse(img, (x1+r, y1+r), (r,r), 180, 0, 90,  color, thickness)
        cv2.ellipse(img, (x2-r, y1+r), (r,r), 270, 0, 90,  color, thickness)
        cv2.ellipse(img, (x1+r, y2-r), (r,r),  90, 0, 90,  color, thickness)
        cv2.ellipse(img, (x2-r, y2-r), (r,r),   0, 0, 90,  color, thickness)


def draw_section_header(panel, text, y, icon=">"):
    """Encabezado de seccion con linea decorativa."""
    put_text(panel, f"{icon} {text}", (20, y), scale=0.52,
             color=C_CYAN, thickness=1)
    cv2.line(panel, (20, y + 6), (PANEL_W - 20, y + 6), C_BORDER, 1)


def draw_hbar(panel, x, y, w, h, value_pct, color, bg=(35, 38, 50),
              label=None, label_right=None, radius=4):
    """
    Barra horizontal con:
      - fondo redondeado
      - relleno con gradiente lateral simulado
      - etiquetas opcionales
    """
    # fondo
    draw_rounded_rect(panel, (x, y), (x + w, y + h), bg, radius=radius)

    # relleno
    filled = max(0, int((value_pct / 100.0) * w))
    if filled > 0:
        # simula gradiente oscureciendo el extremo izquierdo
        dark = tuple(max(0, int(c * 0.5)) for c in color)
        draw_rounded_rect(panel, (x, y), (x + filled, y + h), dark, radius=radius)
        # capa brillante en los 2/3 derechos
        bright_x = x + filled // 3
        if bright_x < x + filled:
            draw_rounded_rect(panel, (bright_x, y), (x + filled, y + h),
                              color, radius=radius)

    # borde
    draw_rounded_rect(panel, (x, y), (x + w, y + h), C_BORDER,
                      radius=radius, thickness=1)

    # etiqueta izquierda
    if label:
        put_text(panel, label, (x + 6, y + h - 3),
                 scale=0.38, color=C_WHITE, thickness=1)

    # etiqueta derecha (porcentaje)
    if label_right:
        put_text(panel, label_right, (x + w + 6, y + h - 3),
                 scale=0.38, color=color, thickness=1)


# ============================================================
# HEATMAP: mapa de calor del rostro
# ============================================================

def generate_heatmap(face_img, target_size=(120, 120)):
    """
    Genera un mapa de calor aproximado del rostro usando
    deteccion de caracteristicas (Laplaciano + blur) como
    proxy visual de las zonas de mayor variacion.
    """
    if face_img is None or face_img.size == 0:
        return np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)

    resized = cv2.resize(face_img, target_size)
    gray    = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # Detectar zonas de alta frecuencia (bordes / texturas)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap = np.abs(lap).astype(np.float32)

    # Suavizar para aspecto de heatmap
    lap = cv2.GaussianBlur(lap, (15, 15), 0)

    # Normalizar a 0-255
    mn, mx = lap.min(), lap.max()
    if mx - mn > 0:
        lap = ((lap - mn) / (mx - mn) * 255).astype(np.uint8)
    else:
        lap = np.zeros_like(lap, dtype=np.uint8)

    # Aplicar colormap INFERNO para aspecto profesional
    heatmap = cv2.applyColorMap(lap, cv2.COLORMAP_INFERNO)

    # Blend 60% heatmap + 40% imagen original
    overlay = cv2.addWeighted(heatmap, 0.65, resized, 0.35, 0)

    return overlay


# ============================================================
# ANALISIS DEEPFACE
# ============================================================

def analyze_face_attributes(face_img):
    """
    Retorna: age (int|None), gender (str), gender_conf (dict),
             dominant_emotion (str), emotions (dict),
             dominant_race (str), race (dict)
    """
    try:
        result = DeepFace.analyze(
            img_path=face_img,
            actions=["age", "emotion", "gender", "race"],
            enforce_detection=False,
            detector_backend="opencv",
            silent=True
        )

        if isinstance(result, list):
            result = result[0]

        age              = result.get("age", None)
        dominant_emotion = result.get("dominant_emotion", "neutral")
        emotions         = result.get("emotion", {})

        # --- Genero ---
        gender_data = result.get("gender", {})
        # DeepFace puede devolver dict {"Man": x, "Woman": y}
        # o string directo segun version
        if isinstance(gender_data, dict):
            dominant_gender = max(gender_data, key=gender_data.get) \
                              if gender_data else "Man"
            gender_conf = gender_data
        else:
            dominant_gender = str(gender_data)
            gender_conf = {dominant_gender: 100.0}

        # --- Etnia ---
        race_data = result.get("race", {})
        dominant_race = result.get("dominant_race", "white")

        return age, dominant_gender, gender_conf, \
               dominant_emotion, emotions, \
               dominant_race, race_data

    except Exception as e:
        print("Error DeepFace:", e)
        return None, "Man", {}, "neutral", {}, "white", {}


# ============================================================
# FUNCIONES DE PROFUNDIDAD
# ============================================================

def get_valid_depth(arr):
    valid = arr[(arr > MIN_DEPTH) & (arr < MAX_DEPTH) & np.isfinite(arr)]
    return valid


def depth_at_point(depth_m, x, y, radius=12):
    h, w = depth_m.shape
    x = int(np.clip(x, 0, w - 1))
    y = int(np.clip(y, 0, h - 1))
    roi = depth_m[max(0, y-radius):min(h, y+radius),
                  max(0, x-radius):min(w, x+radius)]
    v = get_valid_depth(roi)
    return float(np.median(v)) if v.size > 0 else 0.0


def expand_box(x, y, w, h, img_w, img_h, scale=1.15):
    cx, cy = x + w / 2, y + h / 2
    nw, nh = w * scale, h * scale
    x1 = int(np.clip(cx - nw / 2, 0, img_w - 1))
    y1 = int(np.clip(cy - nh / 2, 0, img_h - 1))
    x2 = int(np.clip(cx + nw / 2, 0, img_w - 1))
    y2 = int(np.clip(cy + nh / 2, 0, img_h - 1))
    return x1, y1, x2, y2


def get_largest_face(faces):
    if len(faces) == 0:
        return None
    return max(faces, key=lambda f: f[2] * f[3])


def age_group(age):
    try:
        age = int(age)
    except Exception:
        return "N/D"
    if age < 13:   return "Nino/a"
    if age < 18:   return "Adolescente"
    if age < 30:   return "Joven adulto"
    if age < 45:   return "Adulto joven"
    if age < 60:   return "Adulto"
    return "Adulto mayor"


# ============================================================
# DIBUJO DEL PANEL LATERAL PROFESIONAL
# ============================================================

def draw_panel(age, gender, gender_conf,
               dominant_emotion, emotions,
               dominant_race, race_data,
               face_distance, face_detected, fps):
    """
    Panel lateral oscuro con secciones:
      Header | Edad & Distancia | Genero | Emocion (barras) |
      Etnia (barras) | Heatmap | FPS
    """
    panel = np.full((PANEL_H, PANEL_W, 3), C_BG, dtype=np.uint8)

    # ---- Header ------------------------------------------------
    draw_rounded_rect(panel, (12, 8), (PANEL_W - 12, 58),
                      C_DARK2, radius=8)
    put_text(panel, "ANALISIS FACIAL  |  D435 PRO",
             (24, 36), scale=0.62, color=C_CYAN, thickness=2)
    put_text(panel, datetime.now().strftime("%H:%M:%S"),
             (PANEL_W - 110, 36), scale=0.52, color=C_ACCENT)

    # --- Estado rapido ------------------------------------------
    if not face_detected:
        draw_rounded_rect(panel, (12, 68), (PANEL_W - 12, 108),
                          (30, 20, 20), radius=6)
        put_text(panel, "[X]  Sin rostro detectado",
                 (24, 94), scale=0.58, color=C_RED, thickness=1)
        put_text(panel, f"FPS {fps:.1f}",
                 (PANEL_W - 90, 94), scale=0.52, color=C_GREEN)
        return panel

    # ---- Card: Edad & Distancia --------------------------------
    draw_rounded_rect(panel, (12, 68), (PANEL_W - 12, 130),
                      C_DARK2, radius=8)

    age_str   = f"{int(age)} anos" if age else "N/D"
    group_str = age_group(age) if age else "N/D"
    dist_str  = f"{face_distance:.2f} m" if face_distance > 0 else "sin lectura"

    put_text(panel, "EDAD",     (24, 88),  scale=0.40, color=C_BORDER)
    put_text(panel, age_str,    (24, 112), scale=0.78, color=C_WHITE, thickness=2)
    put_text(panel, group_str,  (110, 112), scale=0.44, color=C_CYAN)

    put_text(panel, "DISTANCIA",   (330, 88),  scale=0.40, color=C_BORDER)
    put_text(panel, dist_str,      (330, 112), scale=0.70, color=C_ACCENT, thickness=2)

    # ---- Card: Genero ------------------------------------------
    draw_rounded_rect(panel, (12, 138), (PANEL_W - 12, 200),
                      C_DARK2, radius=8)
    draw_section_header(panel, "GENERO", 155, icon="[M/F]")

    # Actualizar barras animadas de genero
    man_pct = float(gender_conf.get("Man",   0.0))
    wom_pct = float(gender_conf.get("Woman", 0.0))

    # Normalizar por si no suman 100
    total_g = man_pct + wom_pct
    if total_g > 0:
        man_pct = man_pct / total_g * 100
        wom_pct = wom_pct / total_g * 100

    _gender_bar_m.update(man_pct)
    _gender_bar_w.update(wom_pct)

    gm = _gender_bar_m.value()
    gw = _gender_bar_w.value()

    dominant_label = GENDER_ES.get(gender, gender)
    put_text(panel, dominant_label,
             (24, 175), scale=0.58, color=C_YELLOW, thickness=1)

    BAR_W = 200
    draw_hbar(panel, 180, 161, BAR_W, 14, gm,
              color=C_BLUE, label="H", label_right=f"{gm:.0f}%")
    draw_hbar(panel, 180, 178, BAR_W, 14, gw,
              color=C_MAGENTA, label="M", label_right=f"{gw:.0f}%")

    # ---- Card: Emocion -----------------------------------------
    emo_top = 208
    emo_bot = emo_top + 18 + len(EMOTION_ES) * 30 + 10
    draw_rounded_rect(panel, (12, emo_top), (PANEL_W - 12, emo_bot),
                      C_DARK2, radius=8)
    draw_section_header(panel, "EXPRESION FACIAL", emo_top + 17, icon="[EMO]")

    ORDER_EMO = ["happy", "neutral", "sad", "angry",
                 "surprise", "fear",  "disgust"]

    y = emo_top + 36
    for emo in ORDER_EMO:
        target_val = float(emotions.get(emo, 0.0))
        _anim_bars[emo].update(target_val)
        val   = _anim_bars[emo].value()
        label = EMOTION_ES.get(emo, emo)
        col   = EMOTION_COLOR.get(emo, C_WHITE)
        is_dom = (emo == dominant_emotion)

        # nombre emocion
        t_col = col if is_dom else C_BORDER
        t_th  = 1
        mark  = ">> " if is_dom else "   "
        put_text(panel, mark + label, (20, y + 10),
                 scale=0.40, color=t_col, thickness=t_th)

        draw_hbar(panel, 155, y, 320, 16, val,
                  color=col,
                  label_right=f"{val:.1f}%")
        y += 30

    # ---- Card: Etnia -------------------------------------------
    race_top = emo_bot + 8
    race_bot = race_top + 18 + len(RACE_ES) * 26 + 10
    draw_rounded_rect(panel, (12, race_top), (PANEL_W - 12, race_bot),
                      C_DARK2, radius=8)
    draw_section_header(panel, "ETNIA ESTIMADA *", race_top + 17, icon="[ETN]")

    ORDER_RACE = ["asian", "white", "black",
                  "middle eastern", "latino hispanic", "indian"]
    y = race_top + 36
    for race in ORDER_RACE:
        target_val = float(race_data.get(race, 0.0))
        _anim_race[race].update(target_val)
        val   = _anim_race[race].value()
        label = RACE_ES.get(race, race)
        col   = RACE_COLOR.get(race, C_WHITE)
        is_dom = (race == dominant_race)

        t_col = col if is_dom else C_BORDER
        mark  = ">> " if is_dom else "   "
        put_text(panel, mark + label, (20, y + 9),
                 scale=0.38, color=t_col, thickness=1)

        draw_hbar(panel, 155, y, 320, 14, val,
                  color=col, label_right=f"{val:.1f}%")
        y += 26

    # nota de precision
    put_text(panel, "* Estimacion estadistica con margen de error.",
             (20, race_bot - 2), scale=0.33, color=C_BORDER)

    # ---- FPS ---------------------------------------------------
    put_text(panel, f"FPS  {fps:.1f}",
             (PANEL_W - 100, PANEL_H - 14),
             scale=0.48, color=C_GREEN, thickness=1)

    # Advertir si panel se sale del canvas
    if race_bot > PANEL_H - 20:
        pass  # el contenido se recorta naturalmente

    return panel


# ============================================================
# OVERLAY CAMARA: bounding box estilo HUD
# ============================================================

def draw_hud_box(img, x1, y1, x2, y2, color, label=""):
    """Bounding box con esquinas estilo HUD y etiqueta."""
    corner = 18
    thick  = 2

    # Esquinas
    for (cx, cy, dx, dy) in [
        (x1, y1,  1,  1),
        (x2, y1, -1,  1),
        (x1, y2,  1, -1),
        (x2, y2, -1, -1),
    ]:
        cv2.line(img, (cx, cy), (cx + dx * corner, cy), color, thick)
        cv2.line(img, (cx, cy), (cx, cy + dy * corner), color, thick)

    # Lineas laterales delgadas (fantasma)
    ghost = tuple(max(0, c // 3) for c in color)
    cv2.rectangle(img, (x1, y1), (x2, y2), ghost, 1)

    # Etiqueta
    if label:
        put_text_bg(img, label, (x1, max(20, y1 - 8)),
                    scale=0.50, color=color, bg=(0, 0, 0),
                    thickness=1, pad=4)

    # Punto central
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    cv2.circle(img, (cx, cy), 4, color, -1)
    cv2.circle(img, (cx, cy), 8, color, 1)


def draw_camera_overlay(display, last_box, last_age, last_dominant,
                        last_gender, last_dist, enable_analysis,
                        heatmap_img=None):
    """Dibuja HUD sobre la imagen de camara."""
    h, w = display.shape[:2]

    # ---- Header camara ----------------------------------------
    overlay = display.copy()
    cv2.rectangle(overlay, (0, 0), (w, 54), (0, 0, 0), -1)
    display = cv2.addWeighted(overlay, 0.55, display, 0.45, 0)

    put_text(display, "INTEL REALSENSE D435",
             (14, 22), scale=0.55, color=C_CYAN, thickness=1)
    status = "ANALISIS ON" if enable_analysis else "ANALISIS OFF"
    s_col  = C_GREEN if enable_analysis else C_RED
    put_text(display, f"[A] {status}",
             (14, 44), scale=0.45, color=s_col)

    ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    put_text(display, ts, (w - 220, 22), scale=0.42, color=C_BORDER)

    # ---- Bounding box -----------------------------------------
    if last_box is not None:
        x1, y1, x2, y2 = last_box
        dom_col = EMOTION_COLOR.get(last_dominant, C_WHITE)

        age_str    = f"{int(last_age)} anos" if last_age else "calculando..."
        gender_str = GENDER_ES.get(last_gender, last_gender)
        emo_str    = EMOTION_ES.get(last_dominant, last_dominant)
        dist_str   = f"{last_dist:.2f}m" if last_dist > 0 else "N/D m"

        label = f"{age_str}  {gender_str}  {emo_str}  {dist_str}"
        draw_hud_box(display, x1, y1, x2, y2, dom_col, label)

    # ---- Heatmap (esquina inferior derecha de la camara) ------
    if show_heatmap and heatmap_img is not None:
        hm_h, hm_w = heatmap_img.shape[:2]
        py = h - hm_h - 10
        px = w - hm_w - 10

        # Fondo y borde del minimap
        cv2.rectangle(display,
                      (px - 4, py - 20),
                      (px + hm_w + 4, py + hm_h + 4),
                      C_DARK2, -1)
        cv2.rectangle(display,
                      (px - 4, py - 20),
                      (px + hm_w + 4, py + hm_h + 4),
                      C_BORDER, 1)
        put_text(display, "HEATMAP",
                 (px, py - 6), scale=0.38, color=C_BORDER)

        display[py:py + hm_h, px:px + hm_w] = heatmap_img

    return display


def draw_help(img):
    if not show_help:
        return
    h = img.shape[0]
    overlay = img.copy()
    cv2.rectangle(overlay, (0, h - 90), (640, h), (0, 0, 0), -1)
    img[:] = cv2.addWeighted(overlay, 0.65, img, 0.35, 0)
    put_text(img, "TECLAS:  A=analisis  H=ayuda  F=fullscreen  T=heatmap  S=captura  Q=salir",
             (14, h - 55), scale=0.44, color=C_WHITE)
    put_text(img, "NOTA: genero y etnia son estimaciones estadisticas con margen de error.",
             (14, h - 26), scale=0.38, color=C_BORDER)


# ============================================================
# INICIAR REALSENSE
# ============================================================

pipeline = rs.pipeline()
config   = rs.config()
config.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16,  FPS)
config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)

try:
    profile = pipeline.start(config)
except Exception as e:
    print("ERROR: No se pudo iniciar la Intel RealSense D435.")
    print("Verifica la conexion USB 3.0 y que no este abierta en realsense-viewer.")
    print(e)
    raise SystemExit

align        = rs.align(rs.stream.color)
depth_sensor = profile.get_device().first_depth_sensor()
depth_scale  = depth_sensor.get_depth_scale()

spatial      = rs.spatial_filter()
temporal     = rs.temporal_filter()
hole_filling = rs.hole_filling_filter()

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
if face_cascade.empty():
    print("ERROR: No se pudo cargar haarcascade_frontalface_default.xml")
    pipeline.stop()
    raise SystemExit

print("=" * 54)
print("  RealSense D435 - Analisis Facial Pro")
print("=" * 54)
print(f"  Depth scale : {depth_scale}")
print("  Acciones    : edad | genero | emocion | etnia")
print("  Heatmap     : laplaciano + GaussianBlur + INFERNO")
print("=" * 54)
print("  A  Analisis ON/OFF")
print("  H  Ayuda ON/OFF")
print("  T  Heatmap ON/OFF")
print("  F  Pantalla completa")
print("  S  Guardar captura PNG")
print("  Q  Salir")
print("=" * 54)

# ============================================================
# PRECARGA DE MODELOS DEEPFACE
# Los pesos se descargan UNA SOLA VEZ a ~/.deepface/weights/
# En ejecuciones siguientes se cargan desde disco (rapido).
# ============================================================
print("\n[INIT] Precargando modelos DeepFace...")
print("       (solo descarga la primera vez, luego usa cache local)")
_dummy = np.zeros((100, 100, 3), dtype=np.uint8)
try:
    DeepFace.analyze(
        img_path=_dummy,
        actions=["age", "emotion", "gender", "race"],
        enforce_detection=False,
        detector_backend="opencv",
        silent=True
    )
    print("[INIT] Modelos listos.\n")
except Exception as _e:
    print(f"[INIT] Advertencia al precargar modelos: {_e}\n")

cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)


# ============================================================
# VARIABLES DEL BUCLE
# ============================================================

frame_counter    = 0
prev_time        = time.time()
fps_display      = 0.0

last_age         = None
last_gender      = "Man"
last_gender_conf = {}
last_dominant    = "neutral"
last_emotions    = {}
last_race        = "white"
last_race_data   = {}
last_face_box    = None
last_face_dist   = 0.0
last_heatmap     = None


# ============================================================
# BUCLE PRINCIPAL
# ============================================================

try:
    while True:
        frame_counter += 1

        frames         = pipeline.wait_for_frames()
        aligned        = align.process(frames)
        depth_orig     = aligned.get_depth_frame()
        color_frame    = aligned.get_color_frame()

        if not depth_orig or not color_frame:
            continue

        # Filtros de profundidad
        fd = spatial.process(depth_orig)
        fd = temporal.process(fd)
        fd = hole_filling.process(fd)
        depth_frame = fd.as_depth_frame()
        if not depth_frame:
            continue

        color_img   = np.asanyarray(color_frame.get_data())
        depth_img   = np.asanyarray(depth_frame.get_data())
        depth_m     = depth_img * depth_scale

        display     = color_img.copy()
        gray        = cv2.cvtColor(color_img, cv2.COLOR_BGR2GRAY)

        # Deteccion Haar
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.15, minNeighbors=5, minSize=(80, 80)
        )
        largest     = get_largest_face(faces)
        detected    = largest is not None

        if largest is not None:
            x, y, w, h = largest
            ih, iw     = color_img.shape[:2]
            x1, y1, x2, y2 = expand_box(x, y, w, h, iw, ih, FACE_SCALE)

            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            d  = depth_at_point(depth_m, cx, cy, radius=14)
            if d > 0:
                last_face_dist = d

            last_face_box = (x1, y1, x2, y2)

            # Analisis DeepFace cada N frames
            if enable_analysis and frame_counter % ANALYSIS_INTERVAL == 0:
                crop = color_img[y1:y2, x1:x2]
                if crop.size > 0:
                    (age, gender, gender_conf,
                     dom_emo, emotions,
                     dom_race, race_data) = analyze_face_attributes(crop)

                    if age       is not None: last_age         = age
                    if gender:                last_gender      = gender
                    if gender_conf:           last_gender_conf = gender_conf
                    if dom_emo:               last_dominant    = dom_emo
                    if emotions:              last_emotions    = emotions
                    if dom_race:              last_race        = dom_race
                    if race_data:             last_race_data   = race_data

                    # Regenerar heatmap con cada analisis
                    last_heatmap = generate_heatmap(crop, target_size=(130, 130))

        else:
            last_face_box = None

        # ---- FPS -----------------------------------------------
        now         = time.time()
        dt          = now - prev_time
        prev_time   = now
        if dt > 0:
            fps_display = 0.9 * fps_display + 0.1 * (1.0 / dt)

        # ---- Dibujar camara ------------------------------------
        display = draw_camera_overlay(
            display,
            last_face_box,
            last_age,
            last_dominant,
            last_gender,
            last_face_dist,
            enable_analysis,
            heatmap_img=last_heatmap if show_heatmap else None
        )
        draw_help(display)

        # ---- Panel lateral -------------------------------------
        panel = draw_panel(
            last_age,
            last_gender,
            last_gender_conf,
            last_dominant,
            last_emotions,
            last_race,
            last_race_data,
            last_face_dist,
            detected,
            fps_display
        )

        # ---- Combinar ------------------------------------------
        # El panel interno es PANEL_H=900px; escalarlo a HEIGHT para el hstack
        panel_scaled = cv2.resize(panel, (PANEL_W, HEIGHT),
                                  interpolation=cv2.INTER_AREA)
        combined = np.hstack((display, panel_scaled))
        cv2.imshow(WINDOW_NAME, combined)

        # ---- Teclas --------------------------------------------
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):
            break
        elif key == ord("a"):
            enable_analysis = not enable_analysis
            print(f"Analisis: {'ON' if enable_analysis else 'OFF'}")
        elif key == ord("h"):
            show_help = not show_help
        elif key == ord("t"):
            show_heatmap = not show_heatmap
            print(f"Heatmap: {'ON' if show_heatmap else 'OFF'}")
        elif key == ord("f"):
            fullscreen = not fullscreen
            prop = cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
            cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, prop)
        elif key == ord("s"):
            fname = f"facial_pro_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(fname, combined)
            print(f"Captura guardada: {fname}")

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
    print("Programa finalizado correctamente.")