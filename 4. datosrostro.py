# ============================================================
# RealSense D435 - Analisis Facial Profesional  v3.0
# Edad | Genero | Emocion | Etnia | Heatmap | Distancia
# DeepFace + OpenCV + Intel RealSense
#
# OPTIMIZACIONES v3:
#   1. DeepFace en hilo daemon separado (no bloquea camara)
#   2. CUDA activado para TensorFlow/DeepFace
#   3. Haar Cascade con imagen reducida a la mitad
#   4. Panel lateral pre-renderizado (solo redibuja si hay datos nuevos)
#   5. Haar con equalizeHist para mejor deteccion en condiciones variables
# ============================================================

import os
os.environ["QT_QPA_PLATFORM"]      = "xcb"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"          # muestra errores CUDA si hay
os.environ["TF_ENABLE_ONEDNN_OPTS"]= "0"
os.environ["TF_USE_LEGACY_KERAS"]  = "1"
# Forzar TF a usar GPU si esta disponible
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import cv2
import time
import threading
import numpy as np
import pyrealsense2 as rs
from datetime import datetime
from deepface import DeepFace
from collections import deque


# ============================================================
# CONFIGURACION GENERAL
# ============================================================

WIDTH        = 640
HEIGHT       = 480
FPS          = 30
MIN_DEPTH    = 0.20
MAX_DEPTH    = 5.00
WINDOW_NAME  = "D435 - Analisis Facial Pro"

FACE_SCALE   = 1.15   # expansion del bounding box

# Haar se corre sobre imagen reducida a esta escala (mas rapido)
HAAR_SCALE   = 0.5    # 0.5 = mitad de resolucion para deteccion

# Dimensiones del panel lateral
PANEL_W = 580
PANEL_H = 900   # canvas interno alto; se escala a HEIGHT al mostrar

# ---- Paleta principal (BGR) --------------------------------
C_BG       = (14, 16, 22)
C_BORDER   = (50, 55, 70)
C_WHITE    = (230, 230, 230)
C_CYAN     = (210, 230, 0)
C_YELLOW   = (0, 210, 255)
C_GREEN    = (60, 210, 80)
C_RED      = (50, 50, 210)
C_BLUE     = (200, 100, 30)
C_MAGENTA  = (200, 40, 200)
C_ORANGE   = (0, 140, 255)
C_DARK2    = (22, 26, 36)
C_ACCENT   = (0, 180, 255)

# ---- Flags globales ----------------------------------------
fullscreen      = False
show_help       = True
enable_analysis = True
show_heatmap    = True


# ============================================================
# DICCIONARIOS DE TRADUCCION
# ============================================================

EMOTION_ES = {
    "angry":    "Enojado/a",
    "disgust":  "Disgusto",
    "fear":     "Miedo",
    "happy":    "Feliz",
    "sad":      "Triste",
    "surprise": "Sorprendido/a",
    "neutral":  "Neutral"
}
EMOTION_COLOR = {
    "angry":    C_RED,
    "disgust":  C_ORANGE,
    "fear":     C_MAGENTA,
    "happy":    C_GREEN,
    "sad":      C_BLUE,
    "surprise": C_YELLOW,
    "neutral":  C_WHITE
}
GENDER_ES = {"Man": "Hombre", "Woman": "Mujer"}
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
    def __init__(self, smoothing=0.12):
        self.current   = 0.0
        self.smoothing = smoothing

    def update(self, target):
        self.current += (float(target) - self.current) * self.smoothing

    def value(self):
        return self.current


# smoothing alto = barras mas rapidas (0.35 llega al valor en ~3 updates)
_anim_bars  = {e: AnimatedBar(smoothing=0.35) for e in EMOTION_ES}
_anim_race  = {r: AnimatedBar(smoothing=0.35) for r in RACE_ES}
_gender_m   = AnimatedBar(smoothing=0.40)
_gender_w   = AnimatedBar(smoothing=0.40)


# ============================================================
# HILO DE ANALISIS DEEPFACE  <-- clave para fluidez
# ============================================================

class AnalysisWorker:
    """
    Ejecuta DeepFace.analyze en un hilo daemon.
    El hilo principal entrega crops via put_crop() y
    recoge resultados via get_result() sin bloquear.
    """
    def __init__(self):
        self._lock        = threading.Lock()
        self._new_crop    = None          # crop pendiente de analizar
        self._result      = None          # ultimo resultado disponible
        self._busy        = False         # True mientras analiza
        self._running     = True
        self._thread      = threading.Thread(target=self._loop,
                                             daemon=True, name="DeepFaceWorker")
        self._thread.start()

    def put_crop(self, crop):
        """Entrega un nuevo crop. Se descarta si el worker esta ocupado."""
        if self._busy:
            return
        with self._lock:
            self._new_crop = crop.copy()

    def get_result(self):
        """Retorna (result_dict, heatmap) o None si no hay resultado nuevo."""
        with self._lock:
            r = self._result
            self._result = None
        return r

    def stop(self):
        self._running = False

    def _loop(self):
        while self._running:
            crop = None
            with self._lock:
                if self._new_crop is not None:
                    crop           = self._new_crop
                    self._new_crop = None

            if crop is None:
                time.sleep(0.005)
                continue

            self._busy = True
            try:
                raw = DeepFace.analyze(
                    img_path=crop,
                    actions=["age", "emotion", "gender", "race"],
                    enforce_detection=False,
                    detector_backend="opencv",
                    silent=True
                )
                if isinstance(raw, list):
                    raw = raw[0]

                # Genero
                gd = raw.get("gender", {})
                if isinstance(gd, dict):
                    dominant_gender = max(gd, key=gd.get) if gd else "Man"
                    gender_conf     = gd
                else:
                    dominant_gender = str(gd)
                    gender_conf     = {dominant_gender: 100.0}

                result = {
                    "age":              raw.get("age", None),
                    "dominant_emotion": raw.get("dominant_emotion", "neutral"),
                    "emotion":          raw.get("emotion", {}),
                    "dominant_gender":  dominant_gender,
                    "gender_conf":      gender_conf,
                    "dominant_race":    raw.get("dominant_race", "white"),
                    "race":             raw.get("race", {}),
                    "heatmap":          _gen_heatmap(crop)
                }

                with self._lock:
                    self._result = result

            except Exception as e:
                print(f"[Worker] Error: {e}")

            self._busy = False


# ============================================================
# HEATMAP
# ============================================================

def _gen_heatmap(face_img, size=(130, 130)):
    if face_img is None or face_img.size == 0:
        return np.zeros((size[1], size[0], 3), dtype=np.uint8)
    r   = cv2.resize(face_img, size)
    g   = cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)
    lap = np.abs(cv2.Laplacian(g, cv2.CV_64F)).astype(np.float32)
    lap = cv2.GaussianBlur(lap, (15, 15), 0)
    mn, mx = lap.min(), lap.max()
    if mx - mn > 0:
        lap = ((lap - mn) / (mx - mn) * 255).astype(np.uint8)
    else:
        lap = np.zeros_like(lap, dtype=np.uint8)
    hm = cv2.applyColorMap(lap, cv2.COLORMAP_INFERNO)
    return cv2.addWeighted(hm, 0.65, r, 0.35, 0)


# ============================================================
# FUNCIONES DE PROFUNDIDAD
# ============================================================

def _valid_depth(arr):
    return arr[(arr > MIN_DEPTH) & (arr < MAX_DEPTH) & np.isfinite(arr)]

def depth_at_point(dm, x, y, r=12):
    h, w = dm.shape
    roi  = dm[max(0,y-r):min(h,y+r), max(0,x-r):min(w,x+r)]
    v    = _valid_depth(roi)
    return float(np.median(v)) if v.size > 0 else 0.0

def expand_box(x, y, w, h, iw, ih, s=1.15):
    cx, cy = x + w/2, y + h/2
    nw, nh = w*s, h*s
    return (int(np.clip(cx-nw/2,0,iw-1)), int(np.clip(cy-nh/2,0,ih-1)),
            int(np.clip(cx+nw/2,0,iw-1)), int(np.clip(cy+nh/2,0,ih-1)))

def get_largest_face(faces):
    return max(faces, key=lambda f: f[2]*f[3]) if len(faces) else None

def age_group(age):
    try:   age = int(age)
    except: return "N/D"
    if age < 13:  return "Nino/a"
    if age < 18:  return "Adolescente"
    if age < 30:  return "Joven adulto"
    if age < 45:  return "Adulto joven"
    if age < 60:  return "Adulto"
    return "Adulto mayor"


# ============================================================
# FUNCIONES DE DIBUJO
# ============================================================

def put_text(img, text, org, scale=0.55, color=C_WHITE, thickness=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)

def put_text_bg(img, text, org, scale=0.55, color=C_WHITE,
                bg=C_BG, thickness=1, pad=5):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = org
    cv2.rectangle(img, (x-pad, y-th-pad), (x+tw+pad, y+base+pad), bg, -1)
    cv2.putText(img, text, (x,y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)

def draw_rr(img, pt1, pt2, color, r=8, t=-1):
    """Rectangulo redondeado."""
    x1,y1 = pt1; x2,y2 = pt2
    r = min(r, (x2-x1)//2, (y2-y1)//2)
    if t == -1:
        cv2.rectangle(img, (x1+r,y1), (x2-r,y2), color, -1)
        cv2.rectangle(img, (x1,y1+r), (x2,y2-r), color, -1)
        for cx,cy in [(x1+r,y1+r),(x2-r,y1+r),(x1+r,y2-r),(x2-r,y2-r)]:
            cv2.circle(img,(cx,cy),r,color,-1)
    else:
        for p1,p2 in [((x1+r,y1),(x2-r,y1)),((x1+r,y2),(x2-r,y2)),
                      ((x1,y1+r),(x1,y2-r)),((x2,y1+r),(x2,y2-r))]:
            cv2.line(img,p1,p2,color,t)
        for (cx,cy,a1,a2) in [(x1+r,y1+r,180,270),(x2-r,y1+r,270,360),
                               (x1+r,y2-r,90,180),(x2-r,y2-r,0,90)]:
            cv2.ellipse(img,(cx,cy),(r,r),0,a1,a2,color,t)

def draw_hbar(panel, x, y, w, h, pct, color, label_right=None, r=4):
    bg = (35, 38, 50)
    draw_rr(panel, (x,y), (x+w,y+h), bg, r=r)
    f = max(0, int((pct/100.0)*w))
    if f > 0:
        dark = tuple(max(0,int(c*0.5)) for c in color)
        draw_rr(panel,(x,y),(x+f,y+h),dark,r=r)
        bx = x + f//3
        if bx < x+f:
            draw_rr(panel,(bx,y),(x+f,y+h),color,r=r)
    draw_rr(panel,(x,y),(x+w,y+h),C_BORDER,r=r,t=1)
    if label_right:
        put_text(panel, label_right, (x+w+6, y+h-2), scale=0.38, color=color)

def sec_header(panel, text, y, icon=">"):
    put_text(panel, f"{icon} {text}", (20,y), scale=0.52, color=C_CYAN)
    cv2.line(panel,(20,y+6),(PANEL_W-20,y+6),C_BORDER,1)


# ============================================================
# PANEL LATERAL  (se pre-renderiza en hilo principal)
# ============================================================

def tick_bars(emotions, gender_conf, race_data):
    """
    Avanza la interpolacion de TODAS las barras animadas.
    Se llama cada frame para que la animacion sea fluida
    independientemente de cuando llega un resultado de DeepFace.
    """
    for emo in EMOTION_ES:
        _anim_bars[emo].update(float(emotions.get(emo, 0)))
    for race in RACE_ES:
        _anim_race[race].update(float(race_data.get(race, 0)))
    mp = float(gender_conf.get("Man",   0))
    wp = float(gender_conf.get("Woman", 0))
    t  = mp + wp
    if t > 0: mp, wp = mp/t*100, wp/t*100
    _gender_m.update(mp)
    _gender_w.update(wp)


def draw_panel(age, gender, gender_conf,
               dom_emo, emotions,
               dom_race, race_data,
               dist, detected, fps):

    panel = np.full((PANEL_H, PANEL_W, 3), C_BG, dtype=np.uint8)

    # Header
    draw_rr(panel,(12,8),(PANEL_W-12,58),C_DARK2)
    put_text(panel,"ANALISIS FACIAL  |  D435 PRO",
             (24,36),scale=0.62,color=C_CYAN,thickness=2)
    put_text(panel,datetime.now().strftime("%H:%M:%S"),
             (PANEL_W-110,36),scale=0.52,color=C_ACCENT)

    if not detected:
        draw_rr(panel,(12,68),(PANEL_W-12,108),(30,20,20))
        put_text(panel,"[X]  Sin rostro detectado",
                 (24,94),scale=0.58,color=C_RED)
        put_text(panel,f"FPS {fps:.1f}",(PANEL_W-90,94),scale=0.52,color=C_GREEN)
        return panel

    # --- Edad & Distancia ---
    draw_rr(panel,(12,68),(PANEL_W-12,130),C_DARK2)
    a_str = f"{int(age)} anos" if age else "N/D"
    g_str = age_group(age) if age else "N/D"
    d_str = f"{dist:.2f} m" if dist > 0 else "sin lectura"
    put_text(panel,"EDAD",      (24,88),  scale=0.40,color=C_BORDER)
    put_text(panel,a_str,       (24,112), scale=0.78,color=C_WHITE,thickness=2)
    put_text(panel,g_str,       (110,112),scale=0.44,color=C_CYAN)
    put_text(panel,"DISTANCIA", (330,88), scale=0.40,color=C_BORDER)
    put_text(panel,d_str,       (330,112),scale=0.70,color=C_ACCENT,thickness=2)

    # --- Genero ---
    draw_rr(panel,(12,138),(PANEL_W-12,200),C_DARK2)
    sec_header(panel,"GENERO",155,icon="[M/F]")
    mp = float(gender_conf.get("Man",0))
    wp = float(gender_conf.get("Woman",0))
    t  = mp+wp
    if t>0: mp,wp = mp/t*100, wp/t*100
    # leer valor interpolado (tick_bars ya llamo .update())
    gm,gw = _gender_m.value(), _gender_w.value()
    put_text(panel,GENDER_ES.get(gender,gender),(24,175),scale=0.58,color=C_YELLOW)
    draw_hbar(panel,180,161,200,14,gm,color=C_BLUE,   label_right=f"{gm:.0f}%")
    draw_hbar(panel,180,178,200,14,gw,color=C_MAGENTA,label_right=f"{gw:.0f}%")
    put_text(panel,"H",(185,173),scale=0.35,color=C_WHITE)
    put_text(panel,"M",(185,190),scale=0.35,color=C_WHITE)

    # --- Emociones ---
    emo_top = 208
    emo_bot = emo_top + 22 + len(EMOTION_ES)*30 + 8
    draw_rr(panel,(12,emo_top),(PANEL_W-12,emo_bot),C_DARK2)
    sec_header(panel,"EXPRESION FACIAL",emo_top+17,icon="[EMO]")
    y = emo_top+36
    for emo in ["happy","neutral","sad","angry","surprise","fear","disgust"]:
        # tick_bars ya actualizo, solo leer
        val   = _anim_bars[emo].value()
        label = EMOTION_ES.get(emo,emo)
        col   = EMOTION_COLOR.get(emo,C_WHITE)
        is_d  = emo == dom_emo
        mark  = ">> " if is_d else "   "
        put_text(panel,mark+label,(20,y+10),
                 scale=0.40,color=col if is_d else C_BORDER)
        draw_hbar(panel,155,y,320,16,val,color=col,label_right=f"{val:.1f}%")
        y += 30

    # --- Etnia ---
    race_top = emo_bot+8
    race_bot = race_top+22+len(RACE_ES)*26+12
    draw_rr(panel,(12,race_top),(PANEL_W-12,race_bot),C_DARK2)
    sec_header(panel,"ETNIA ESTIMADA *",race_top+17,icon="[ETN]")
    y = race_top+36
    for race in ["asian","white","black","middle eastern","latino hispanic","indian"]:
        # tick_bars ya actualizo, solo leer
        val   = _anim_race[race].value()
        label = RACE_ES.get(race,race)
        col   = RACE_COLOR.get(race,C_WHITE)
        is_d  = race == dom_race
        mark  = ">> " if is_d else "   "
        put_text(panel,mark+label,(20,y+9),
                 scale=0.38,color=col if is_d else C_BORDER)
        draw_hbar(panel,155,y,320,14,val,color=col,label_right=f"{val:.1f}%")
        y += 26

    put_text(panel,"* Estimacion estadistica con margen de error.",
             (20,race_bot-2),scale=0.33,color=C_BORDER)

    put_text(panel,f"FPS  {fps:.1f}",
             (PANEL_W-100,PANEL_H-14),scale=0.48,color=C_GREEN)
    return panel


# ============================================================
# OVERLAY CAMARA
# ============================================================

def draw_hud_box(img, x1,y1,x2,y2, color, label=""):
    c = 18
    for (px,py,dx,dy) in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(img,(px,py),(px+dx*c,py),color,2)
        cv2.line(img,(px,py),(px,py+dy*c),color,2)
    ghost = tuple(max(0,v//3) for v in color)
    cv2.rectangle(img,(x1,y1),(x2,y2),ghost,1)
    if label:
        put_text_bg(img,label,(x1,max(20,y1-8)),scale=0.50,color=color,pad=4)
    cx,cy=(x1+x2)//2,(y1+y2)//2
    cv2.circle(img,(cx,cy),4,color,-1)
    cv2.circle(img,(cx,cy),8,color,1)

def draw_camera_overlay(display, box, age, dom_emo, gender,
                        dist, en_analysis, heatmap=None):
    h,w = display.shape[:2]
    ov  = display.copy()
    cv2.rectangle(ov,(0,0),(w,54),(0,0,0),-1)
    display = cv2.addWeighted(ov,0.55,display,0.45,0)
    put_text(display,"INTEL REALSENSE D435",(14,22),scale=0.55,color=C_CYAN)
    s_col = C_GREEN if en_analysis else C_RED
    put_text(display,f"[A] {'ANALISIS ON' if en_analysis else 'ANALISIS OFF'}",
             (14,44),scale=0.45,color=s_col)
    put_text(display,datetime.now().strftime("%Y-%m-%d  %H:%M:%S"),
             (w-220,22),scale=0.42,color=C_BORDER)

    if box is not None:
        x1,y1,x2,y2 = box
        col = EMOTION_COLOR.get(dom_emo,C_WHITE)
        a_s = f"{int(age)} anos" if age else "calculando..."
        lbl = f"{a_s}  {GENDER_ES.get(gender,gender)}  {EMOTION_ES.get(dom_emo,dom_emo)}  {dist:.2f}m" \
              if dist > 0 else \
              f"{a_s}  {GENDER_ES.get(gender,gender)}  {EMOTION_ES.get(dom_emo,dom_emo)}"
        draw_hud_box(display,x1,y1,x2,y2,col,lbl)

    if show_heatmap and heatmap is not None:
        hh,hw = heatmap.shape[:2]
        py,px = h-hh-10, w-hw-10
        cv2.rectangle(display,(px-4,py-20),(px+hw+4,py+hh+4),C_DARK2,-1)
        cv2.rectangle(display,(px-4,py-20),(px+hw+4,py+hh+4),C_BORDER,1)
        put_text(display,"HEATMAP",(px,py-6),scale=0.38,color=C_BORDER)
        display[py:py+hh, px:px+hw] = heatmap
    return display

def draw_help(img):
    if not show_help: return
    h = img.shape[0]
    ov = img.copy()
    cv2.rectangle(ov,(0,h-90),(640,h),(0,0,0),-1)
    img[:] = cv2.addWeighted(ov,0.65,img,0.35,0)
    put_text(img,"TECLAS:  A=analisis  H=ayuda  F=fullscreen  T=heatmap  S=captura  Q=salir",
             (14,h-55),scale=0.44,color=C_WHITE)
    put_text(img,"NOTA: genero y etnia son estimaciones estadisticas con margen de error.",
             (14,h-26),scale=0.38,color=C_BORDER)


# ============================================================
# INICIAR REALSENSE
# ============================================================

pipeline = rs.pipeline()
config   = rs.config()
config.enable_stream(rs.stream.depth,WIDTH,HEIGHT,rs.format.z16, FPS)
config.enable_stream(rs.stream.color,WIDTH,HEIGHT,rs.format.bgr8,FPS)

try:
    profile = pipeline.start(config)
except Exception as e:
    print("ERROR: No se pudo iniciar la Intel RealSense D435.")
    print(e); raise SystemExit

align        = rs.align(rs.stream.color)
depth_sensor = profile.get_device().first_depth_sensor()
depth_scale  = depth_sensor.get_depth_scale()
spatial      = rs.spatial_filter()
temporal     = rs.temporal_filter()
hole_fill    = rs.hole_filling_filter()

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
if face_cascade.empty():
    print("ERROR: haarcascade no encontrado"); pipeline.stop(); raise SystemExit

print("=" * 56)
print("  RealSense D435 - Analisis Facial Pro  v3.0")
print("=" * 56)
print(f"  Depth scale : {depth_scale}")
print(f"  Haar scale  : {HAAR_SCALE}x (deteccion acelerada)")
print("  DeepFace    : hilo separado (no bloquea camara)")
print("  CUDA        : activado si disponible")
print("=" * 56)
print("  A  Analisis ON/OFF    H  Ayuda ON/OFF")
print("  T  Heatmap ON/OFF     F  Pantalla completa")
print("  S  Guardar captura    Q  Salir")
print("=" * 56)

# ---- Precarga de modelos -----------------------------------
print("\n[INIT] Precargando modelos DeepFace (una sola vez)...")
_dummy = np.zeros((100,100,3),dtype=np.uint8)
try:
    DeepFace.analyze(_dummy,actions=["age","emotion","gender","race"],
                     enforce_detection=False,detector_backend="opencv",
                     silent=True)
    print("[INIT] Modelos listos.\n")
except Exception as _e:
    print(f"[INIT] Advertencia: {_e}\n")

# ---- Iniciar worker ----------------------------------------
worker = AnalysisWorker()

cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)


# ============================================================
# VARIABLES DEL BUCLE
# ============================================================

frame_counter  = 0
prev_time      = time.time()
fps_display    = 0.0
fps_history    = deque(maxlen=30)   # para FPS mas suave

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

# Panel pre-renderizado (se reutiliza entre frames si no hay datos nuevos)
cached_panel     = None
panel_dirty      = True   # True = hay que redibujar


# ============================================================
# BUCLE PRINCIPAL
# ============================================================

# Imagen reducida para Haar (reutilizable entre frames)
_small_gray = None

try:
    while True:
        frame_counter += 1

        # ---- Captura RealSense --------------------------------
        frames      = pipeline.wait_for_frames()
        aligned     = align.process(frames)
        depth_orig  = aligned.get_depth_frame()
        color_frame = aligned.get_color_frame()
        if not depth_orig or not color_frame:
            continue

        fd = spatial.process(depth_orig)
        fd = temporal.process(fd)
        fd = hole_fill.process(fd)
        depth_frame = fd.as_depth_frame()
        if not depth_frame:
            continue

        color_img = np.asanyarray(color_frame.get_data())
        depth_img = np.asanyarray(depth_frame.get_data())
        depth_m   = depth_img * depth_scale
        display   = color_img.copy()

        # ---- Deteccion Haar en imagen reducida ----------------
        # Reducir a HAAR_SCALE para que detectMultiScale sea ~4x mas rapido
        ih, iw = color_img.shape[:2]
        sw, sh = int(iw*HAAR_SCALE), int(ih*HAAR_SCALE)
        small  = cv2.resize(color_img,(sw,sh),interpolation=cv2.INTER_NEAREST)
        gray_s = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        cv2.equalizeHist(gray_s, gray_s)   # mejor deteccion en sombras

        faces_s = face_cascade.detectMultiScale(
            gray_s, scaleFactor=1.15, minNeighbors=5,
            minSize=(int(80*HAAR_SCALE), int(80*HAAR_SCALE))
        )

        # Escalar coords de vuelta a resolucion original
        if len(faces_s):
            inv = 1.0 / HAAR_SCALE
            faces = np.array([[int(x*inv),int(y*inv),int(w*inv),int(h*inv)]
                               for x,y,w,h in faces_s])
        else:
            faces = []

        largest  = get_largest_face(faces)
        detected = largest is not None

        if largest is not None:
            x,y,w,h = largest
            x1,y1,x2,y2 = expand_box(x,y,w,h,iw,ih,FACE_SCALE)
            cx,cy = (x1+x2)//2, (y1+y2)//2
            d     = depth_at_point(depth_m,cx,cy,14)
            if d > 0:
                last_face_dist = d
            last_face_box = (x1,y1,x2,y2)

            # Enviar crop al worker si analisis activo
            if enable_analysis:
                crop = color_img[y1:y2, x1:x2]
                if crop.size > 0:
                    worker.put_crop(crop)
        else:
            last_face_box = None

        # ---- Recoger resultado del worker ---------------------
        result = worker.get_result()
        if result is not None:
            if result["age"]         is not None: last_age         = result["age"]
            if result["dominant_gender"]:         last_gender      = result["dominant_gender"]
            if result["gender_conf"]:             last_gender_conf = result["gender_conf"]
            if result["dominant_emotion"]:        last_dominant    = result["dominant_emotion"]
            if result["emotion"]:                 last_emotions    = result["emotion"]
            if result["dominant_race"]:           last_race        = result["dominant_race"]
            if result["race"]:                    last_race_data   = result["race"]
            if result["heatmap"] is not None:     last_heatmap     = result["heatmap"]
            panel_dirty = True   # nueva info -> redibujar panel

        # ---- Avanzar barras animadas CADA FRAME ---------------
        # Esto hace que la interpolacion sea fluida al ritmo de la camara,
        # no al ritmo de DeepFace (que es mucho mas lento)
        tick_bars(last_emotions, last_gender_conf, last_race_data)

        # ---- FPS suavizado ------------------------------------
        now  = time.time()
        dt   = now - prev_time
        prev_time = now
        if dt > 0:
            fps_history.append(1.0/dt)
            fps_display = sum(fps_history)/len(fps_history)

        # ---- Panel lateral (redibuja cada frame para animar barras) -
        raw_panel   = draw_panel(
            last_age, last_gender, last_gender_conf,
            last_dominant, last_emotions,
            last_race, last_race_data,
            last_face_dist, detected, fps_display
        )
        cached_panel = cv2.resize(raw_panel,(PANEL_W,HEIGHT),
                                  interpolation=cv2.INTER_AREA)
        panel_dirty = False

        # ---- Dibujar overlay camara ---------------------------
        display = draw_camera_overlay(
            display, last_face_box, last_age, last_dominant,
            last_gender, last_face_dist, enable_analysis,
            heatmap=last_heatmap if show_heatmap else None
        )
        draw_help(display)

        # ---- Combinar y mostrar -------------------------------
        combined = np.hstack((display, cached_panel))
        cv2.imshow(WINDOW_NAME, combined)

        # ---- Teclas -------------------------------------------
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
            cv2.setWindowProperty(WINDOW_NAME,cv2.WND_PROP_FULLSCREEN,prop)
        elif key == ord("s"):
            fname = f"facial_pro_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(fname, combined)
            print(f"Captura guardada: {fname}")

finally:
    worker.stop()
    pipeline.stop()
    cv2.destroyAllWindows()
    print("Programa finalizado correctamente.")