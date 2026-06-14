# Detecta objetos usando YOLO + esqueleto + profundidad + radar 2D
import os
os.environ["QT_QPA_PLATFORM"] = "xcb"

import cv2
import time
import numpy as np
import pyrealsense2 as rs
from datetime import datetime
from ultralytics import YOLO

try:
    import torch
    CUDA_AVAILABLE = torch.cuda.is_available()
except Exception:
    CUDA_AVAILABLE = False


# ============================================================
# CONFIGURACION GENERAL
# ============================================================

WIDTH = 640
HEIGHT = 480
FPS = 30

MIN_DEPTH = 0.20
MAX_DEPTH = 5.00

YOLO_CONF = 0.35
POSE_CONF = 0.35
YOLO_IMGSZ = 640

# Ejecuta YOLO cada N frames para que sea mas fluido.
# Si tienes buena GPU puedes poner 1.
YOLO_INTERVAL = 2

WINDOW_NAME = "EXPO D435 + YOLO + ESQUELETO + PROFUNDIDAD + RADAR"

# Estados activables con teclas
show_yolo = True
show_pose = True
show_depth_map = True
show_center_distance = True
show_radar = True
show_help = True
fullscreen = False

# Radar
RADAR_WIDTH = 480
RADAR_HEIGHT = 480
RADAR_MAX_DISTANCE = 5.0

# Colores BGR
COLOR_GREEN = (0, 255, 0)
COLOR_YELLOW = (0, 255, 255)
COLOR_RED = (0, 0, 255)
COLOR_WHITE = (255, 255, 255)
COLOR_BLUE = (255, 120, 0)
COLOR_CYAN = (255, 255, 0)
COLOR_MAGENTA = (255, 0, 255)
COLOR_BLACK = (0, 0, 0)
COLOR_GRAY = (80, 80, 80)
COLOR_DARK = (10, 10, 10)
COLOR_RADAR_GRID = (40, 80, 40)
COLOR_RADAR_TEXT = (120, 255, 120)


# ============================================================
# FUNCIONES AUXILIARES
# ============================================================

def distance_color(distance):
    """
    Cambia el color segun la distancia.
    Rojo: muy cerca
    Amarillo: distancia media
    Verde: lejos / seguro
    """
    if distance <= 0:
        return COLOR_WHITE
    if distance < 0.80:
        return COLOR_RED
    elif distance < 1.50:
        return COLOR_YELLOW
    else:
        return COLOR_GREEN


def get_valid_depth_values(depth_meters):
    valid = depth_meters[
        (depth_meters > MIN_DEPTH) &
        (depth_meters < MAX_DEPTH) &
        np.isfinite(depth_meters)
    ]
    return valid


def get_distance_from_bbox(depth_meters, x1, y1, x2, y2):
    """
    Calcula una distancia robusta dentro de la caja detectada.
    Usa la zona central de la caja para evitar bordes ruidosos.
    """
    h, w = depth_meters.shape

    x1 = int(max(0, min(x1, w - 1)))
    y1 = int(max(0, min(y1, h - 1)))
    x2 = int(max(0, min(x2, w - 1)))
    y2 = int(max(0, min(y2, h - 1)))

    if x2 <= x1 or y2 <= y1:
        return 0.0

    bw = x2 - x1
    bh = y2 - y1

    cx1 = int(x1 + bw * 0.30)
    cy1 = int(y1 + bh * 0.30)
    cx2 = int(x1 + bw * 0.70)
    cy2 = int(y1 + bh * 0.70)

    roi = depth_meters[cy1:cy2, cx1:cx2]
    valid = get_valid_depth_values(roi)

    if valid.size == 0:
        return 0.0

    return float(np.median(valid))


def get_distance_from_point(depth_meters, x, y, radius=8):
    """
    Calcula distancia alrededor de un punto.
    Util para centro, cabeza, manos, torso, etc.
    """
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


def draw_text_with_background(img, text, org, scale=0.6, color=COLOR_WHITE, bg=COLOR_BLACK, thickness=2):
    x, y = org
    font = cv2.FONT_HERSHEY_SIMPLEX

    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)

    cv2.rectangle(
        img,
        (x - 4, y - th - 6),
        (x + tw + 4, y + baseline + 4),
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


def make_depth_colormap(depth_meters):
    depth_clipped = np.clip(depth_meters, MIN_DEPTH, MAX_DEPTH)

    depth_normalized = cv2.normalize(
        depth_clipped,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    depth_colormap = cv2.applyColorMap(
        depth_normalized.astype(np.uint8),
        cv2.COLORMAP_JET
    )

    return depth_colormap


# ============================================================
# RADAR 2D
# ============================================================

def add_radar_item(radar_items, label, x_pixel, distance, kind="objeto"):
    if distance <= 0:
        return

    if distance < MIN_DEPTH or distance > RADAR_MAX_DISTANCE:
        return

    x_norm = (x_pixel - WIDTH / 2) / (WIDTH / 2)
    x_norm = float(np.clip(x_norm, -1.0, 1.0))

    radar_items.append({
        "label": label,
        "x_norm": x_norm,
        "distance": float(distance),
        "kind": kind
    })


def draw_radar_panel(radar_items):
    panel = np.zeros((RADAR_HEIGHT, RADAR_WIDTH, 3), dtype=np.uint8)
    panel[:] = (5, 15, 5)

    origin_x = RADAR_WIDTH // 2
    origin_y = RADAR_HEIGHT - 45

    radar_radius = RADAR_HEIGHT - 95

    # Titulo
    draw_text_with_background(
        panel,
        "RADAR 2D - TOP VIEW",
        (25, 35),
        scale=0.70,
        color=COLOR_RADAR_TEXT,
        bg=(0, 40, 0)
    )

    draw_text_with_background(
        panel,
        "Camara D435",
        (origin_x - 55, origin_y + 25),
        scale=0.45,
        color=COLOR_WHITE,
        bg=(0, 40, 0)
    )

    # Campo de vision
    left_end = (
        int(origin_x - radar_radius * 0.75),
        int(origin_y - radar_radius)
    )

    right_end = (
        int(origin_x + radar_radius * 0.75),
        int(origin_y - radar_radius)
    )

    cv2.line(panel, (origin_x, origin_y), left_end, COLOR_RADAR_GRID, 1, cv2.LINE_AA)
    cv2.line(panel, (origin_x, origin_y), right_end, COLOR_RADAR_GRID, 1, cv2.LINE_AA)

    # Linea central
    cv2.line(
        panel,
        (origin_x, origin_y),
        (origin_x, 70),
        (0, 120, 0),
        1,
        cv2.LINE_AA
    )

    # Arcos de distancia
    for dist in [1, 2, 3, 4, 5]:
        r = int((dist / RADAR_MAX_DISTANCE) * radar_radius)

        cv2.ellipse(
            panel,
            (origin_x, origin_y),
            (r, r),
            0,
            180,
            360,
            COLOR_RADAR_GRID,
            1,
            cv2.LINE_AA
        )

        label_y = origin_y - r
        draw_text_with_background(
            panel,
            f"{dist}m",
            (origin_x + 8, label_y + 5),
            scale=0.38,
            color=COLOR_RADAR_TEXT,
            bg=(0, 25, 0),
            thickness=1
        )

    # Camara
    cv2.circle(panel, (origin_x, origin_y), 13, COLOR_CYAN, -1, cv2.LINE_AA)
    cv2.circle(panel, (origin_x, origin_y), 18, COLOR_WHITE, 2, cv2.LINE_AA)

    # Ordenar por distancia para dibujar primero los lejanos y luego los cercanos
    radar_items_sorted = sorted(radar_items, key=lambda item: item["distance"], reverse=True)

    # Dibujar maximo 12 elementos para no saturar
    for idx, item in enumerate(radar_items_sorted[:12]):
        distance = item["distance"]
        x_norm = item["x_norm"]
        label = item["label"]
        kind = item["kind"]

        r = (distance / RADAR_MAX_DISTANCE) * radar_radius

        px = int(origin_x + x_norm * r * 0.85)
        py = int(origin_y - r)

        col = distance_color(distance)

        if kind == "persona":
            size = 11
            cv2.circle(panel, (px, py), size + 5, COLOR_BLACK, -1, cv2.LINE_AA)
            cv2.circle(panel, (px, py), size, col, -1, cv2.LINE_AA)
            cv2.circle(panel, (px, py), size + 2, COLOR_WHITE, 1, cv2.LINE_AA)
            short_label = "P"
        elif kind == "mano":
            size = 8
            cv2.circle(panel, (px, py), size + 4, COLOR_BLACK, -1, cv2.LINE_AA)
            cv2.circle(panel, (px, py), size, COLOR_MAGENTA, -1, cv2.LINE_AA)
            short_label = "H"
        else:
            size = 7
            cv2.circle(panel, (px, py), size + 4, COLOR_BLACK, -1, cv2.LINE_AA)
            cv2.circle(panel, (px, py), size, col, -1, cv2.LINE_AA)
            short_label = "O"

        cv2.putText(
            panel,
            short_label,
            (px - 5, py + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            COLOR_BLACK,
            2,
            cv2.LINE_AA
        )

        # Etiqueta
        label_text = f"{label[:10]} {distance:.1f}m"

        label_x = px + 12
        label_y = py - 8

        if label_x > RADAR_WIDTH - 150:
            label_x = px - 145

        if label_y < 65:
            label_y = py + 22

        draw_text_with_background(
            panel,
            label_text,
            (label_x, label_y),
            scale=0.38,
            color=col,
            bg=(0, 25, 0),
            thickness=1
        )

    # Lista inferior
    near_items = sorted(
        [item for item in radar_items if item["distance"] > 0],
        key=lambda item: item["distance"]
    )

    y0 = 72

    if len(near_items) == 0:
        draw_text_with_background(
            panel,
            "Sin objetos con profundidad",
            (25, y0),
            scale=0.48,
            color=COLOR_YELLOW,
            bg=(0, 35, 0)
        )
    else:
        draw_text_with_background(
            panel,
            "Mas cercanos:",
            (25, y0),
            scale=0.48,
            color=COLOR_WHITE,
            bg=(0, 35, 0)
        )

        for i, item in enumerate(near_items[:4]):
            txt = f"{i+1}. {item['label'][:14]}  {item['distance']:.2f}m"
            col = distance_color(item["distance"])

            draw_text_with_background(
                panel,
                txt,
                (25, y0 + 28 + i * 25),
                scale=0.42,
                color=col,
                bg=(0, 30, 0),
                thickness=1
            )

    return panel


# ============================================================
# PANELES
# ============================================================

def draw_status_panel(img, fps_value, center_distance):
    overlay = img.copy()
    cv2.rectangle(overlay, (10, 10), (630, 190), COLOR_BLACK, -1)
    img[:] = cv2.addWeighted(overlay, 0.60, img, 0.40, 0)

    draw_text_with_background(
        img,
        "EXPO INTEL REALSENSE D435 + IA",
        (25, 40),
        scale=0.75,
        color=COLOR_WHITE
    )

    status_yolo = "ON" if show_yolo else "OFF"
    status_pose = "ON" if show_pose else "OFF"
    status_depth = "ON" if show_depth_map else "OFF"
    status_center = "ON" if show_center_distance else "OFF"
    status_radar = "ON" if show_radar else "OFF"

    draw_text_with_background(
        img,
        f"YOLO [O]: {status_yolo} | Esqueleto [E]: {status_pose}",
        (25, 75),
        scale=0.55,
        color=COLOR_CYAN
    )

    draw_text_with_background(
        img,
        f"Profundidad [M]: {status_depth} | Centro [C]: {status_center}",
        (25, 105),
        scale=0.55,
        color=COLOR_YELLOW
    )

    draw_text_with_background(
        img,
        f"Radar [R]: {status_radar}",
        (25, 135),
        scale=0.55,
        color=COLOR_GREEN
    )

    if center_distance > 0:
        text_dist = f"Distancia centro: {center_distance:.2f} m"
        col = distance_color(center_distance)
    else:
        text_dist = "Distancia centro: sin lectura"
        col = COLOR_WHITE

    draw_text_with_background(
        img,
        f"{text_dist} | FPS: {fps_value:.1f}",
        (25, 165),
        scale=0.60,
        color=col
    )


def draw_help_panel(img):
    if not show_help:
        return

    h, w = img.shape[:2]
    x = 15
    y = h - 150

    overlay = img.copy()
    cv2.rectangle(overlay, (10, y - 30), (620, h - 10), COLOR_BLACK, -1)
    img[:] = cv2.addWeighted(overlay, 0.60, img, 0.40, 0)

    lines = [
        "TECLAS: O=YOLO | E=Esqueleto | M=Mapa profundidad | R=Radar",
        "C=Distancia centro | A=Todo ON/OFF | H=Ayuda | F=Pantalla completa",
        "S=Guardar captura | Q o ESC=Salir"
    ]

    yy = y
    for line in lines:
        draw_text_with_background(img, line, (x, yy), scale=0.50, color=COLOR_WHITE)
        yy += 35


# ============================================================
# YOLO OBJETOS
# ============================================================

def draw_yolo_detections(img, det_result, depth_meters, model_names):
    if det_result is None:
        return 0, []

    if det_result.boxes is None:
        return 0, []

    boxes = det_result.boxes

    count = 0
    radar_items = []

    for box in boxes:
        xyxy = box.xyxy[0].cpu().numpy()
        cls_id = int(box.cls[0].cpu().numpy())
        conf = float(box.conf[0].cpu().numpy())

        x1, y1, x2, y2 = xyxy
        distance = get_distance_from_bbox(depth_meters, x1, y1, x2, y2)

        label_name = model_names.get(cls_id, str(cls_id))
        col = distance_color(distance)

        x1 = int(x1)
        y1 = int(y1)
        x2 = int(x2)
        y2 = int(y2)

        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)

        if distance > 0:
            label = f"{label_name} {conf:.2f} | {distance:.2f} m"
        else:
            label = f"{label_name} {conf:.2f} | sin profundidad"

        draw_text_with_background(
            img,
            label,
            (x1, max(25, y1 - 8)),
            scale=0.50,
            color=col
        )

        # Punto central del objeto
        obj_cx = int((x1 + x2) / 2)
        obj_cy = int((y1 + y2) / 2)
        cv2.circle(img, (obj_cx, obj_cy), 4, col, -1)

        add_radar_item(
            radar_items,
            label_name,
            obj_cx,
            distance,
            kind="objeto"
        )

        count += 1

    return count, radar_items


# ============================================================
# ESQUELETO / POSE
# ============================================================

SKELETON = [
    (5, 7), (7, 9),       # brazo izquierdo
    (6, 8), (8, 10),      # brazo derecho
    (5, 6),               # hombros
    (5, 11), (6, 12),     # torso
    (11, 12),             # cadera
    (11, 13), (13, 15),   # pierna izquierda
    (12, 14), (14, 16),   # pierna derecha
    (0, 1), (0, 2),       # nariz a ojos
    (1, 3), (2, 4)        # ojos a orejas
]


def draw_pose_skeleton(img, pose_result, depth_meters):
    if pose_result is None:
        return 0, []

    if pose_result.keypoints is None:
        return 0, []

    keypoints_obj = pose_result.keypoints

    if keypoints_obj.xy is None:
        return 0, []

    kpts_xy = keypoints_obj.xy.cpu().numpy()

    if keypoints_obj.conf is not None:
        kpts_conf = keypoints_obj.conf.cpu().numpy()
    else:
        kpts_conf = np.ones((kpts_xy.shape[0], kpts_xy.shape[1]))

    if pose_result.boxes is not None:
        boxes_xyxy = pose_result.boxes.xyxy.cpu().numpy()
    else:
        boxes_xyxy = None

    people_count = 0
    radar_items = []

    for i, person in enumerate(kpts_xy):
        confs = kpts_conf[i]

        person_distance = 0.0
        person_x_for_radar = None

        if boxes_xyxy is not None and i < len(boxes_xyxy):
            x1, y1, x2, y2 = boxes_xyxy[i]
            person_distance = get_distance_from_bbox(depth_meters, x1, y1, x2, y2)
            col = distance_color(person_distance)

            cv2.rectangle(
                img,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                col,
                2
            )

            person_x_for_radar = int((x1 + x2) / 2)
        else:
            col = COLOR_MAGENTA

        # Dibujar lineas del esqueleto
        for a, b in SKELETON:
            if a >= len(person) or b >= len(person):
                continue

            if confs[a] < POSE_CONF or confs[b] < POSE_CONF:
                continue

            xa, ya = int(person[a][0]), int(person[a][1])
            xb, yb = int(person[b][0]), int(person[b][1])

            cv2.line(img, (xa, ya), (xb, yb), COLOR_MAGENTA, 3)

        # Dibujar puntos
        for j, point in enumerate(person):
            if confs[j] < POSE_CONF:
                continue

            x, y = int(point[0]), int(point[1])
            cv2.circle(img, (x, y), 4, COLOR_CYAN, -1)

        # Distancia aproximada del torso
        torso_points = []

        for idx in [5, 6, 11, 12]:
            if idx < len(person) and confs[idx] >= POSE_CONF:
                torso_points.append(person[idx])

        if len(torso_points) > 0:
            torso_points = np.array(torso_points)
            tx = int(np.mean(torso_points[:, 0]))
            ty = int(np.mean(torso_points[:, 1]))

            torso_distance = get_distance_from_point(depth_meters, tx, ty, radius=12)

            if torso_distance > 0:
                person_distance = torso_distance
                person_x_for_radar = tx

            cv2.circle(img, (tx, ty), 8, COLOR_RED, -1)

            if person_distance > 0:
                draw_text_with_background(
                    img,
                    f"Persona {i + 1}: {person_distance:.2f} m",
                    (tx + 10, ty),
                    scale=0.55,
                    color=distance_color(person_distance)
                )

        if person_x_for_radar is not None and person_distance > 0:
            add_radar_item(
                radar_items,
                f"Persona {i + 1}",
                person_x_for_radar,
                person_distance,
                kind="persona"
            )

        # Distancia de manos si existen
        # 9 = muneca izquierda, 10 = muneca derecha
        for hand_idx, hand_name in [(9, "mano izq"), (10, "mano der")]:
            if hand_idx < len(person) and confs[hand_idx] >= POSE_CONF:
                hx, hy = int(person[hand_idx][0]), int(person[hand_idx][1])
                hand_distance = get_distance_from_point(depth_meters, hx, hy, radius=10)

                if hand_distance > 0:
                    cv2.circle(img, (hx, hy), 8, distance_color(hand_distance), 2)

                    draw_text_with_background(
                        img,
                        f"{hand_name}: {hand_distance:.2f} m",
                        (hx + 10, hy - 10),
                        scale=0.45,
                        color=distance_color(hand_distance)
                    )

                    add_radar_item(
                        radar_items,
                        hand_name,
                        hx,
                        hand_distance,
                        kind="mano"
                    )

        people_count += 1

    return people_count, radar_items


# ============================================================
# CARGA DE MODELOS YOLO
# ============================================================

print("==============================================")
print(" Cargando modelos de IA")
print("==============================================")

device = 0 if CUDA_AVAILABLE else "cpu"

if CUDA_AVAILABLE:
    print("Usando GPU CUDA para YOLO.")
else:
    print("Usando CPU para YOLO. Si va lento, aumenta YOLO_INTERVAL a 3 o 4.")

try:
    det_model = YOLO("yolo11n.pt")
    pose_model = YOLO("yolo11n-pose.pt")
except Exception as e:
    print("ERROR cargando modelos YOLO.")
    print("Si es la primera vez, necesitas internet para descargar yolo11n.pt y yolo11n-pose.pt.")
    print(e)
    raise SystemExit

print("Modelos cargados correctamente.")


# ============================================================
# CONFIGURACION REALSENSE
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

print("==============================================")
print(" Intel RealSense D435 - Expo IA + Radar")
print("==============================================")
print(f"Escala de profundidad: {depth_scale}")
print("Controles:")
print("  O   : activar/desactivar YOLO objetos")
print("  E   : activar/desactivar esqueleto humano")
print("  M   : activar/desactivar mapa de profundidad")
print("  R   : activar/desactivar radar")
print("  C   : activar/desactivar distancia central")
print("  A   : activar/desactivar todos los analisis")
print("  H   : mostrar/ocultar ayuda")
print("  F   : pantalla completa")
print("  S   : guardar captura")
print("  Q   : salir")
print("==============================================")

cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

prev_time = time.time()
fps_display = 0.0
frame_counter = 0

last_det_result = None
last_pose_result = None

try:
    while True:
        frame_counter += 1

        # ====================================================
        # CAPTURA REALSENSE
        # ====================================================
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

        radar_items = []

        # ====================================================
        # DISTANCIA CENTRAL
        # ====================================================
        h, w = depth_meters.shape
        cx = w // 2
        cy = h // 2

        center_distance = get_distance_from_point(depth_meters, cx, cy, radius=12)

        if show_center_distance:
            cv2.drawMarker(
                display,
                (cx, cy),
                COLOR_YELLOW,
                markerType=cv2.MARKER_CROSS,
                markerSize=35,
                thickness=2
            )

            if center_distance > 0:
                cv2.circle(display, (cx, cy), 12, distance_color(center_distance), 2)

                draw_text_with_background(
                    display,
                    f"{center_distance:.2f} m",
                    (cx + 15, cy - 15),
                    scale=0.65,
                    color=distance_color(center_distance)
                )

        # ====================================================
        # YOLO CADA N FRAMES
        # ====================================================
        run_ai_this_frame = frame_counter % YOLO_INTERVAL == 0

        if run_ai_this_frame:
            if show_yolo:
                try:
                    det_result = det_model.predict(
                        source=color_image,
                        conf=YOLO_CONF,
                        imgsz=YOLO_IMGSZ,
                        device=device,
                        verbose=False
                    )[0]
                    last_det_result = det_result
                except Exception as e:
                    print("Error en YOLO objetos:", e)
                    last_det_result = None
            else:
                last_det_result = None

            if show_pose:
                try:
                    pose_result = pose_model.predict(
                        source=color_image,
                        conf=YOLO_CONF,
                        imgsz=YOLO_IMGSZ,
                        device=device,
                        verbose=False
                    )[0]
                    last_pose_result = pose_result
                except Exception as e:
                    print("Error en YOLO pose:", e)
                    last_pose_result = None
            else:
                last_pose_result = None

        # ====================================================
        # DIBUJAR RESULTADOS
        # ====================================================
        object_count = 0
        people_count = 0

        if show_yolo:
            object_count, obj_radar_items = draw_yolo_detections(
                display,
                last_det_result,
                depth_meters,
                det_model.names
            )
            radar_items.extend(obj_radar_items)

        if show_pose:
            people_count, pose_radar_items = draw_pose_skeleton(
                display,
                last_pose_result,
                depth_meters
            )
            radar_items.extend(pose_radar_items)

        # ====================================================
        # FPS
        # ====================================================
        now = time.time()
        dt = now - prev_time
        prev_time = now

        if dt > 0:
            fps_display = 0.90 * fps_display + 0.10 * (1.0 / dt)

        # ====================================================
        # PANEL PRINCIPAL
        # ====================================================
        draw_status_panel(display, fps_display, center_distance)

        draw_text_with_background(
            display,
            f"Objetos: {object_count} | Personas: {people_count} | Radar: {len(radar_items)}",
            (25, 190),
            scale=0.55,
            color=COLOR_WHITE
        )

        draw_help_panel(display)

        # ====================================================
        # MAPA DE PROFUNDIDAD
        # ====================================================
        panels = [display]

        if show_depth_map:
            depth_colormap = make_depth_colormap(depth_meters)

            draw_text_with_background(
                depth_colormap,
                "Mapa de profundidad RealSense D435",
                (25, 40),
                scale=0.70,
                color=COLOR_WHITE
            )

            draw_text_with_background(
                depth_colormap,
                "La IA detecta objetos/personas y la D435 mide distancia real",
                (25, 75),
                scale=0.48,
                color=COLOR_WHITE
            )

            panels.append(depth_colormap)

        # ====================================================
        # RADAR
        # ====================================================
        if show_radar:
            radar_panel = draw_radar_panel(radar_items)
            panels.append(radar_panel)

        combined = np.hstack(panels)

        cv2.imshow(WINDOW_NAME, combined)

        # ====================================================
        # TECLAS
        # ====================================================
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == 27:
            break

        elif key == ord("o"):
            show_yolo = not show_yolo
            print(f"YOLO objetos: {'ON' if show_yolo else 'OFF'}")

        elif key == ord("e"):
            show_pose = not show_pose
            print(f"Esqueleto humano: {'ON' if show_pose else 'OFF'}")

        elif key == ord("m"):
            show_depth_map = not show_depth_map
            print(f"Mapa profundidad: {'ON' if show_depth_map else 'OFF'}")

        elif key == ord("r"):
            show_radar = not show_radar
            print(f"Radar: {'ON' if show_radar else 'OFF'}")

        elif key == ord("c"):
            show_center_distance = not show_center_distance
            print(f"Distancia centro: {'ON' if show_center_distance else 'OFF'}")

        elif key == ord("h"):
            show_help = not show_help
            print(f"Ayuda: {'ON' if show_help else 'OFF'}")

        elif key == ord("a"):
            new_state = not (
                show_yolo and
                show_pose and
                show_depth_map and
                show_center_distance and
                show_radar
            )

            show_yolo = new_state
            show_pose = new_state
            show_depth_map = new_state
            show_center_distance = new_state
            show_radar = new_state

            print(f"Todos los analisis: {'ON' if new_state else 'OFF'}")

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
            filename = f"captura_expo_d435_yolo_radar_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(filename, combined)
            print(f"Captura guardada: {filename}")

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
    print("Programa finalizado correctamente.")