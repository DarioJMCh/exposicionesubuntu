# Detecta persona, distancia, esqueleto 2D y avatar robot solido 2.5D
# Version mejorada: el robot NO gira solo y ya no es un esqueleto.
# Panel 1: Persona real
# Panel 2: Esqueleto detectado
# Panel 3: Avatar robot solido copiando la pose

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

POSE_CONF = 0.35
YOLO_IMGSZ = 640
POSE_INTERVAL = 2

WINDOW_NAME = "PERSONA REAL -> ESQUELETO -> AVATAR ROBOT"

show_skeleton = True
show_avatar = True
show_distance = True
show_help = True
fullscreen = False

# Colores BGR
COLOR_GREEN = (0, 255, 0)
COLOR_YELLOW = (0, 255, 255)
COLOR_RED = (0, 0, 255)
COLOR_WHITE = (255, 255, 255)
COLOR_BLACK = (0, 0, 0)
COLOR_CYAN = (255, 255, 0)
COLOR_MAGENTA = (255, 0, 255)
COLOR_BLUE = (255, 120, 0)
COLOR_ORANGE = (0, 165, 255)
COLOR_GRAY = (80, 80, 80)
COLOR_DARK = (12, 12, 12)
COLOR_DARK_BLUE = (100, 55, 0)
COLOR_ROBOT_BODY = (180, 180, 180)
COLOR_ROBOT_BODY_2 = (110, 110, 110)
COLOR_ROBOT_HEAD = (210, 210, 210)
COLOR_ROBOT_JOINT = (40, 40, 40)
COLOR_ROBOT_EYE = (0, 255, 120)
COLOR_ROBOT_CHEST = (0, 180, 255)

# Esqueleto COCO usado por YOLO Pose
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

ROBOT_ARMS = [
    (5, 7), (7, 9),
    (6, 8), (8, 10)
]

ROBOT_LEGS = [
    (11, 13), (13, 15),
    (12, 14), (14, 16)
]

ROBOT_BODY_LINES = [
    (5, 6),
    (11, 12),
    (5, 11),
    (6, 12)
]


# ============================================================
# FUNCIONES DE TEXTO Y COLOR
# ============================================================

def distance_color(distance):
    if distance <= 0:
        return COLOR_WHITE
    if distance < 0.80:
        return COLOR_RED
    elif distance < 1.50:
        return COLOR_YELLOW
    else:
        return COLOR_GREEN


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


def create_dark_panel(title):
    panel = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    panel[:] = COLOR_DARK

    draw_text_with_background(
        panel,
        title,
        (20, 40),
        scale=0.75,
        color=COLOR_CYAN
    )

    return panel


# ============================================================
# FUNCIONES DE PROFUNDIDAD
# ============================================================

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


def get_distance_from_bbox(depth_meters, x1, y1, x2, y2):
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


# ============================================================
# PERSONA PRINCIPAL
# ============================================================

def valid_point(kpts, confs, idx):
    if idx >= len(kpts):
        return False
    if confs[idx] < POSE_CONF:
        return False
    if not np.isfinite(kpts[idx][0]) or not np.isfinite(kpts[idx][1]):
        return False
    return True


def valid_avatar_point(pts, idx):
    if idx >= len(pts):
        return False
    if not np.isfinite(pts[idx][0]) or not np.isfinite(pts[idx][1]):
        return False
    return True


def get_bbox_from_keypoints(kpts, confs):
    valid = confs >= POSE_CONF

    if np.sum(valid) == 0:
        return None

    xs = kpts[valid, 0]
    ys = kpts[valid, 1]

    x1 = np.min(xs)
    y1 = np.min(ys)
    x2 = np.max(xs)
    y2 = np.max(ys)

    return np.array([x1, y1, x2, y2], dtype=np.float32)


def get_torso_point(kpts, confs):
    torso_indices = [5, 6, 11, 12]
    points = []

    for idx in torso_indices:
        if idx < len(kpts) and confs[idx] >= POSE_CONF:
            points.append(kpts[idx])

    if len(points) == 0:
        return None

    points = np.array(points)
    tx = int(np.mean(points[:, 0]))
    ty = int(np.mean(points[:, 1]))

    return tx, ty


def extract_main_person(pose_result, depth_meters):
    if pose_result is None:
        return None, 0

    if pose_result.keypoints is None:
        return None, 0

    if pose_result.keypoints.xy is None:
        return None, 0

    kpts_all = pose_result.keypoints.xy.cpu().numpy()

    if pose_result.keypoints.conf is not None:
        confs_all = pose_result.keypoints.conf.cpu().numpy()
    else:
        confs_all = np.ones((kpts_all.shape[0], kpts_all.shape[1]))

    if pose_result.boxes is not None:
        boxes_all = pose_result.boxes.xyxy.cpu().numpy()
    else:
        boxes_all = None

    people_count = len(kpts_all)

    if people_count == 0:
        return None, 0

    best_person = None
    best_score = -1

    for i in range(people_count):
        kpts = kpts_all[i]
        confs = confs_all[i]

        if boxes_all is not None and i < len(boxes_all):
            box = boxes_all[i]
        else:
            box = get_bbox_from_keypoints(kpts, confs)

        if box is None:
            continue

        x1, y1, x2, y2 = box
        area = max(1, (x2 - x1) * (y2 - y1))

        torso = get_torso_point(kpts, confs)

        if torso is not None:
            tx, ty = torso
            torso_distance = get_distance_from_point(depth_meters, tx, ty, radius=12)
        else:
            torso_distance = get_distance_from_bbox(depth_meters, x1, y1, x2, y2)

        score = area

        if torso_distance > 0:
            score += 50000.0 / (torso_distance + 0.3)

        if score > best_score:
            best_score = score
            best_person = {
                "kpts": kpts,
                "confs": confs,
                "box": box,
                "distance": torso_distance
            }

    return best_person, people_count


# ============================================================
# GESTOS
# ============================================================

def detect_gesture(kpts, confs):
    left_up = False
    right_up = False

    # 5 hombro izq, 6 hombro der, 9 muneca izq, 10 muneca der
    if valid_point(kpts, confs, 5) and valid_point(kpts, confs, 9):
        if kpts[9][1] < kpts[5][1]:
            left_up = True

    if valid_point(kpts, confs, 6) and valid_point(kpts, confs, 10):
        if kpts[10][1] < kpts[6][1]:
            right_up = True

    if left_up and right_up:
        return "AMBAS MANOS ARRIBA"

    if right_up:
        return "MANO DERECHA ARRIBA"

    if left_up:
        return "MANO IZQUIERDA ARRIBA"

    if valid_point(kpts, confs, 5) and valid_point(kpts, confs, 6) and valid_point(kpts, confs, 9) and valid_point(kpts, confs, 10):
        sh_y = (kpts[5][1] + kpts[6][1]) / 2.0
        lw_y = kpts[9][1]
        rw_y = kpts[10][1]

        if abs(lw_y - sh_y) < 50 and abs(rw_y - sh_y) < 50:
            return "POSE T"

    return ""


# ============================================================
# TRANSFORMACION A AVATAR
# ============================================================

def transform_to_avatar(kpts, confs, box):
    avatar_points = np.full((len(kpts), 2), np.nan, dtype=np.float32)

    if box is None:
        return avatar_points

    x1, y1, x2, y2 = box

    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    src_cx = (x1 + x2) / 2.0
    src_cy = (y1 + y2) / 2.0

    dst_cx = WIDTH / 2.0
    dst_cy = HEIGHT / 2.0 + 35

    scale_x = (WIDTH * 0.58) / bw
    scale_y = (HEIGHT * 0.78) / bh
    scale = min(scale_x, scale_y)

    scale = min(scale, 1.70)

    for i in range(len(kpts)):
        if confs[i] >= POSE_CONF:
            x = kpts[i][0]
            y = kpts[i][1]

            ax = (x - src_cx) * scale + dst_cx
            ay = (y - src_cy) * scale + dst_cy

            avatar_points[i] = [ax, ay]

    return avatar_points


def smooth_points(previous, current, confs, alpha=0.35):
    if previous is None:
        return current

    smoothed = current.copy()

    for i in range(len(current)):
        current_valid = np.isfinite(current[i][0]) and np.isfinite(current[i][1])
        previous_valid = np.isfinite(previous[i][0]) and np.isfinite(previous[i][1])

        if current_valid and previous_valid and confs[i] >= POSE_CONF:
            smoothed[i] = alpha * current[i] + (1.0 - alpha) * previous[i]

    return smoothed


# ============================================================
# DIBUJO DE PERSONA REAL
# ============================================================

def draw_real_person_panel(real_img, person, people_count, fps_display):
    panel = real_img.copy()

    overlay = panel.copy()
    cv2.rectangle(overlay, (10, 10), (630, 145), COLOR_BLACK, -1)
    panel = cv2.addWeighted(overlay, 0.55, panel, 0.45, 0)

    draw_text_with_background(
        panel,
        "1) PERSONA REAL",
        (25, 40),
        scale=0.75,
        color=COLOR_WHITE
    )

    draw_text_with_background(
        panel,
        f"Personas detectadas: {people_count}",
        (25, 75),
        scale=0.60,
        color=COLOR_CYAN
    )

    draw_text_with_background(
        panel,
        f"FPS: {fps_display:.1f}",
        (25, 110),
        scale=0.60,
        color=COLOR_GREEN
    )

    if person is None:
        draw_text_with_background(
            panel,
            "Esperando persona...",
            (25, 140),
            scale=0.60,
            color=COLOR_YELLOW
        )
        return panel

    x1, y1, x2, y2 = person["box"]
    d = person["distance"]
    col = distance_color(d)

    cv2.rectangle(
        panel,
        (int(x1), int(y1)),
        (int(x2), int(y2)),
        col,
        3
    )

    if d > 0 and show_distance:
        text = f"Distancia torso: {d:.2f} m"
    else:
        text = "Distancia torso: sin lectura"

    draw_text_with_background(
        panel,
        text,
        (int(x1), max(170, int(y1) - 10)),
        scale=0.60,
        color=col
    )

    return panel


# ============================================================
# DIBUJO DE ESQUELETO 2D
# ============================================================

def draw_human_skeleton(panel, kpts, confs, line_color=COLOR_MAGENTA, point_color=COLOR_CYAN):
    for a, b in SKELETON:
        if valid_point(kpts, confs, a) and valid_point(kpts, confs, b):
            xa, ya = int(kpts[a][0]), int(kpts[a][1])
            xb, yb = int(kpts[b][0]), int(kpts[b][1])
            cv2.line(panel, (xa, ya), (xb, yb), line_color, 3, cv2.LINE_AA)

    for i in range(len(kpts)):
        if valid_point(kpts, confs, i):
            x, y = int(kpts[i][0]), int(kpts[i][1])
            cv2.circle(panel, (x, y), 5, point_color, -1, cv2.LINE_AA)


def draw_skeleton_panel(person):
    panel = create_dark_panel("2) ESQUELETO DETECTADO")

    if not show_skeleton:
        draw_text_with_background(
            panel,
            "Esqueleto OFF - tecla E",
            (120, HEIGHT // 2),
            scale=0.75,
            color=COLOR_YELLOW
        )
        return panel

    if person is None:
        draw_text_with_background(
            panel,
            "No hay persona detectada",
            (120, HEIGHT // 2),
            scale=0.75,
            color=COLOR_YELLOW
        )
        return panel

    kpts = person["kpts"]
    confs = person["confs"]
    d = person["distance"]

    draw_human_skeleton(panel, kpts, confs)

    if d > 0 and show_distance:
        draw_text_with_background(
            panel,
            f"Distancia: {d:.2f} m",
            (20, 80),
            scale=0.60,
            color=distance_color(d)
        )

    gesture = detect_gesture(kpts, confs)

    if gesture != "":
        draw_text_with_background(
            panel,
            f"Gesto: {gesture}",
            (20, 115),
            scale=0.60,
            color=COLOR_GREEN
        )

    return panel


# ============================================================
# DIBUJO DEL AVATAR ROBOT SOLIDO
# ============================================================

def draw_capsule(panel, p1, p2, color, thickness=22, outline=True):
    if not np.isfinite(p1[0]) or not np.isfinite(p1[1]):
        return
    if not np.isfinite(p2[0]) or not np.isfinite(p2[1]):
        return

    x1, y1 = int(p1[0]), int(p1[1])
    x2, y2 = int(p2[0]), int(p2[1])

    if outline:
        cv2.line(panel, (x1, y1), (x2, y2), COLOR_BLACK, thickness + 8, cv2.LINE_AA)
        cv2.circle(panel, (x1, y1), (thickness + 8) // 2, COLOR_BLACK, -1, cv2.LINE_AA)
        cv2.circle(panel, (x2, y2), (thickness + 8) // 2, COLOR_BLACK, -1, cv2.LINE_AA)

    cv2.line(panel, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
    cv2.circle(panel, (x1, y1), thickness // 2, color, -1, cv2.LINE_AA)
    cv2.circle(panel, (x2, y2), thickness // 2, color, -1, cv2.LINE_AA)


def draw_robot_joint(panel, p, radius=13):
    if not np.isfinite(p[0]) or not np.isfinite(p[1]):
        return

    x, y = int(p[0]), int(p[1])

    cv2.circle(panel, (x, y), radius + 4, COLOR_BLACK, -1, cv2.LINE_AA)
    cv2.circle(panel, (x, y), radius, COLOR_ROBOT_JOINT, -1, cv2.LINE_AA)
    cv2.circle(panel, (x, y), radius - 5, COLOR_CYAN, 2, cv2.LINE_AA)


def draw_robot_hand(panel, p):
    if not np.isfinite(p[0]) or not np.isfinite(p[1]):
        return

    x, y = int(p[0]), int(p[1])

    cv2.circle(panel, (x, y), 20, COLOR_BLACK, -1, cv2.LINE_AA)
    cv2.circle(panel, (x, y), 16, COLOR_ROBOT_HEAD, -1, cv2.LINE_AA)
    cv2.circle(panel, (x, y), 9, COLOR_ROBOT_CHEST, 2, cv2.LINE_AA)


def draw_robot_foot(panel, p):
    if not np.isfinite(p[0]) or not np.isfinite(p[1]):
        return

    x, y = int(p[0]), int(p[1])

    cv2.ellipse(
        panel,
        (x, y),
        (28, 13),
        0,
        0,
        360,
        COLOR_BLACK,
        -1,
        cv2.LINE_AA
    )

    cv2.ellipse(
        panel,
        (x, y),
        (23, 10),
        0,
        0,
        360,
        COLOR_ROBOT_BODY,
        -1,
        cv2.LINE_AA
    )


def draw_robot_head(panel, pts):
    head_center = None

    if valid_avatar_point(pts, 0):
        head_center = pts[0].copy()
    elif valid_avatar_point(pts, 5) and valid_avatar_point(pts, 6):
        sx = (pts[5][0] + pts[6][0]) / 2.0
        sy = (pts[5][1] + pts[6][1]) / 2.0
        head_center = np.array([sx, sy - 75], dtype=np.float32)

    if head_center is None:
        return

    hx, hy = int(head_center[0]), int(head_center[1])

    if valid_avatar_point(pts, 5) and valid_avatar_point(pts, 6):
        shoulder_width = abs(pts[5][0] - pts[6][0])
        size = int(max(55, min(105, shoulder_width * 0.48)))
    else:
        size = 70

    x1 = hx - size // 2
    y1 = hy - size // 2
    x2 = hx + size // 2
    y2 = hy + size // 2

    # Sombra
    cv2.rectangle(panel, (x1 - 6, y1 - 6), (x2 + 6, y2 + 6), COLOR_BLACK, -1, cv2.LINE_AA)

    # Cabeza
    cv2.rectangle(panel, (x1, y1), (x2, y2), COLOR_ROBOT_HEAD, -1, cv2.LINE_AA)
    cv2.rectangle(panel, (x1, y1), (x2, y2), COLOR_CYAN, 3, cv2.LINE_AA)

    # Orejas mecanicas
    cv2.rectangle(panel, (x1 - 15, hy - 12), (x1, hy + 12), COLOR_ROBOT_BODY_2, -1, cv2.LINE_AA)
    cv2.rectangle(panel, (x2, hy - 12), (x2 + 15, hy + 12), COLOR_ROBOT_BODY_2, -1, cv2.LINE_AA)

    # Ojos
    eye_y = hy - int(size * 0.12)
    eye_dx = int(size * 0.20)

    cv2.circle(panel, (hx - eye_dx, eye_y), 8, COLOR_BLACK, -1, cv2.LINE_AA)
    cv2.circle(panel, (hx + eye_dx, eye_y), 8, COLOR_BLACK, -1, cv2.LINE_AA)

    cv2.circle(panel, (hx - eye_dx, eye_y), 5, COLOR_ROBOT_EYE, -1, cv2.LINE_AA)
    cv2.circle(panel, (hx + eye_dx, eye_y), 5, COLOR_ROBOT_EYE, -1, cv2.LINE_AA)

    # Boca
    mouth_y = hy + int(size * 0.22)
    cv2.rectangle(
        panel,
        (hx - int(size * 0.22), mouth_y - 4),
        (hx + int(size * 0.22), mouth_y + 4),
        COLOR_BLACK,
        -1,
        cv2.LINE_AA
    )

    cv2.line(
        panel,
        (hx - int(size * 0.18), mouth_y),
        (hx + int(size * 0.18), mouth_y),
        COLOR_ROBOT_EYE,
        2,
        cv2.LINE_AA
    )

    # Antena
    cv2.line(panel, (hx, y1), (hx, y1 - 28), COLOR_CYAN, 3, cv2.LINE_AA)
    cv2.circle(panel, (hx, y1 - 34), 7, COLOR_RED, -1, cv2.LINE_AA)


def draw_robot_torso(panel, pts):
    if valid_avatar_point(pts, 5) and valid_avatar_point(pts, 6) and valid_avatar_point(pts, 11) and valid_avatar_point(pts, 12):
        p_sh_l = pts[5]
        p_sh_r = pts[6]
        p_hip_l = pts[11]
        p_hip_r = pts[12]

        polygon = np.array([
            [int(p_sh_l[0]), int(p_sh_l[1])],
            [int(p_sh_r[0]), int(p_sh_r[1])],
            [int(p_hip_r[0]), int(p_hip_r[1])],
            [int(p_hip_l[0]), int(p_hip_l[1])]
        ], dtype=np.int32)

        cv2.fillConvexPoly(panel, polygon, COLOR_ROBOT_BODY_2, cv2.LINE_AA)
        cv2.polylines(panel, [polygon], True, COLOR_BLACK, 8, cv2.LINE_AA)
        cv2.polylines(panel, [polygon], True, COLOR_CYAN, 3, cv2.LINE_AA)

        center_x = int(np.mean(polygon[:, 0]))
        center_y = int(np.mean(polygon[:, 1]))

        # Pecho luminoso
        cv2.circle(panel, (center_x, center_y), 23, COLOR_BLACK, -1, cv2.LINE_AA)
        cv2.circle(panel, (center_x, center_y), 18, COLOR_ROBOT_CHEST, -1, cv2.LINE_AA)
        cv2.circle(panel, (center_x, center_y), 9, COLOR_WHITE, 2, cv2.LINE_AA)

        # Lineas de placa
        cv2.line(panel, (center_x - 35, center_y - 35), (center_x + 35, center_y - 35), COLOR_BLACK, 2)
        cv2.line(panel, (center_x - 40, center_y + 35), (center_x + 40, center_y + 35), COLOR_BLACK, 2)

    elif valid_avatar_point(pts, 5) and valid_avatar_point(pts, 6):
        p_sh_l = pts[5]
        p_sh_r = pts[6]

        sx1, sy1 = int(p_sh_l[0]), int(p_sh_l[1])
        sx2, sy2 = int(p_sh_r[0]), int(p_sh_r[1])

        cx = int((sx1 + sx2) / 2)
        cy = int((sy1 + sy2) / 2)

        shoulder_width = int(abs(sx2 - sx1))
        body_w = max(80, shoulder_width)
        body_h = 120

        x1 = cx - body_w // 2
        y1 = cy
        x2 = cx + body_w // 2
        y2 = cy + body_h

        cv2.rectangle(panel, (x1, y1), (x2, y2), COLOR_BLACK, -1, cv2.LINE_AA)
        cv2.rectangle(panel, (x1 + 5, y1 + 5), (x2 - 5, y2 - 5), COLOR_ROBOT_BODY_2, -1, cv2.LINE_AA)
        cv2.rectangle(panel, (x1 + 5, y1 + 5), (x2 - 5, y2 - 5), COLOR_CYAN, 3, cv2.LINE_AA)

        cv2.circle(panel, (cx, cy + body_h // 2), 18, COLOR_ROBOT_CHEST, -1, cv2.LINE_AA)


def draw_robot_limbs(panel, pts):
    # Brazos
    for a, b in ROBOT_ARMS:
        if valid_avatar_point(pts, a) and valid_avatar_point(pts, b):
            draw_capsule(panel, pts[a], pts[b], COLOR_ROBOT_BODY, thickness=22)

    # Piernas
    for a, b in ROBOT_LEGS:
        if valid_avatar_point(pts, a) and valid_avatar_point(pts, b):
            draw_capsule(panel, pts[a], pts[b], COLOR_ROBOT_BODY_2, thickness=26)

    # Manos
    for idx in [9, 10]:
        if valid_avatar_point(pts, idx):
            draw_robot_hand(panel, pts[idx])

    # Pies
    for idx in [15, 16]:
        if valid_avatar_point(pts, idx):
            draw_robot_foot(panel, pts[idx])

    # Articulaciones
    for idx in [5, 6, 7, 8, 11, 12, 13, 14]:
        if valid_avatar_point(pts, idx):
            draw_robot_joint(panel, pts[idx], radius=12)


def draw_robot_neck(panel, pts):
    if valid_avatar_point(pts, 0) and valid_avatar_point(pts, 5) and valid_avatar_point(pts, 6):
        hx, hy = int(pts[0][0]), int(pts[0][1])
        sx = int((pts[5][0] + pts[6][0]) / 2)
        sy = int((pts[5][1] + pts[6][1]) / 2)

        draw_capsule(
            panel,
            np.array([hx, hy + 30]),
            np.array([sx, sy]),
            COLOR_ROBOT_BODY,
            thickness=18
        )


def draw_robot_avatar_panel(person, smoothed_avatar_points):
    panel = create_dark_panel("3) AVATAR ROBOT")

    # Fondo tipo escenario
    for y in range(100, HEIGHT, 40):
        cv2.line(panel, (40, y), (WIDTH - 40, y), (28, 28, 28), 1)

    for x in range(60, WIDTH, 60):
        cv2.line(panel, (x, 90), (WIDTH // 2, HEIGHT - 40), (25, 25, 25), 1)

    if not show_avatar:
        draw_text_with_background(
            panel,
            "Avatar OFF - tecla R",
            (145, HEIGHT // 2),
            scale=0.75,
            color=COLOR_YELLOW
        )
        return panel

    if person is None or smoothed_avatar_points is None:
        draw_text_with_background(
            panel,
            "Esperando movimiento humano...",
            (85, HEIGHT // 2),
            scale=0.75,
            color=COLOR_YELLOW
        )
        return panel

    pts = smoothed_avatar_points
    d = person["distance"]

    # Orden de dibujo: piernas, torso, brazos, cabeza, articulaciones
    draw_robot_limbs(panel, pts)
    draw_robot_torso(panel, pts)
    draw_robot_neck(panel, pts)
    draw_robot_head(panel, pts)

    if d > 0 and show_distance:
        draw_text_with_background(
            panel,
            f"Copiando pose humana | {d:.2f} m",
            (20, 80),
            scale=0.58,
            color=distance_color(d)
        )

    gesture = detect_gesture(person["kpts"], person["confs"])

    if gesture != "":
        draw_text_with_background(
            panel,
            f"Comando gestual: {gesture}",
            (20, 115),
            scale=0.58,
            color=COLOR_GREEN
        )

    draw_text_with_background(
        panel,
        "Robot solido 2.5D - sin giro automatico",
        (20, HEIGHT - 25),
        scale=0.50,
        color=COLOR_WHITE
    )

    return panel


# ============================================================
# PANEL DE AYUDA
# ============================================================

def draw_help_footer(combined):
    if not show_help:
        return combined

    h, w = combined.shape[:2]

    overlay = combined.copy()
    cv2.rectangle(overlay, (10, h - 55), (w - 10, h - 10), COLOR_BLACK, -1)
    combined = cv2.addWeighted(overlay, 0.65, combined, 0.35, 0)

    text = "E=Esqueleto | R=Avatar robot | D=Distancia | A=Todo ON/OFF | H=Ayuda | F=Pantalla completa | S=Captura | Q=Salir"

    draw_text_with_background(
        combined,
        text,
        (25, h - 25),
        scale=0.55,
        color=COLOR_WHITE
    )

    return combined


# ============================================================
# CARGA DE YOLO POSE
# ============================================================

print("==============================================")
print(" Cargando YOLO Pose")
print("==============================================")

device = 0 if CUDA_AVAILABLE else "cpu"

if CUDA_AVAILABLE:
    print("Usando GPU CUDA.")
else:
    print("Usando CPU. Si va lento, sube POSE_INTERVAL a 3 o 4.")

try:
    pose_model = YOLO("yolo11n-pose.pt")
except Exception as e:
    print("ERROR cargando yolo11n-pose.pt")
    print("Si es la primera vez, necesitas internet para descargar el modelo.")
    print(e)
    raise SystemExit

print("Modelo cargado correctamente.")


# ============================================================
# CONFIGURACION REALSENSE D435
# ============================================================

pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, FPS)
config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)

try:
    profile = pipeline.start(config)
except Exception as e:
    print("ERROR: No se pudo iniciar la Intel RealSense D435.")
    print("Verifica que este conectada por USB 3.0.")
    print("Verifica tambien que realsense-viewer este cerrado.")
    print(e)
    raise SystemExit

align = rs.align(rs.stream.color)

depth_sensor = profile.get_device().first_depth_sensor()
depth_scale = depth_sensor.get_depth_scale()

spatial = rs.spatial_filter()
temporal = rs.temporal_filter()
hole_filling = rs.hole_filling_filter()

print("==============================================")
print(" PERSONA REAL -> ESQUELETO -> AVATAR ROBOT")
print("==============================================")
print(f"Escala de profundidad: {depth_scale}")
print("Teclas:")
print("  E : activar/desactivar esqueleto")
print("  R : activar/desactivar avatar robot")
print("  D : activar/desactivar distancia")
print("  A : activar/desactivar todo")
print("  H : ayuda")
print("  F : pantalla completa")
print("  S : guardar captura")
print("  Q : salir")
print("==============================================")

cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

prev_time = time.time()
fps_display = 0.0
frame_counter = 0

last_pose_result = None
smoothed_avatar_points = None


# ============================================================
# BUCLE PRINCIPAL
# ============================================================

try:
    while True:
        frame_counter += 1

        # ----------------------------------------------------
        # Captura RealSense
        # ----------------------------------------------------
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

        # ----------------------------------------------------
        # YOLO Pose cada N frames
        # ----------------------------------------------------
        run_pose = frame_counter % POSE_INTERVAL == 0

        if run_pose:
            try:
                last_pose_result = pose_model.predict(
                    source=color_image,
                    conf=POSE_CONF,
                    imgsz=YOLO_IMGSZ,
                    device=device,
                    verbose=False
                )[0]
            except Exception as e:
                print("Error YOLO Pose:", e)
                last_pose_result = None

        # ----------------------------------------------------
        # Extraer persona principal
        # ----------------------------------------------------
        person, people_count = extract_main_person(last_pose_result, depth_meters)

        if person is not None:
            avatar_points = transform_to_avatar(
                person["kpts"],
                person["confs"],
                person["box"]
            )

            smoothed_avatar_points = smooth_points(
                smoothed_avatar_points,
                avatar_points,
                person["confs"],
                alpha=0.40
            )
        else:
            smoothed_avatar_points = None

        # ----------------------------------------------------
        # FPS
        # ----------------------------------------------------
        now = time.time()
        dt = now - prev_time
        prev_time = now

        if dt > 0:
            fps_display = 0.90 * fps_display + 0.10 * (1.0 / dt)

        # ----------------------------------------------------
        # Crear paneles
        # ----------------------------------------------------
        real_panel = draw_real_person_panel(
            color_image,
            person,
            people_count,
            fps_display
        )

        skeleton_panel = draw_skeleton_panel(person)

        avatar_panel = draw_robot_avatar_panel(
            person,
            smoothed_avatar_points
        )

        combined = np.hstack((real_panel, skeleton_panel, avatar_panel))
        combined = draw_help_footer(combined)

        cv2.imshow(WINDOW_NAME, combined)

        # ----------------------------------------------------
        # Teclas
        # ----------------------------------------------------
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == 27:
            break

        elif key == ord("e"):
            show_skeleton = not show_skeleton
            print(f"Esqueleto: {'ON' if show_skeleton else 'OFF'}")

        elif key == ord("r"):
            show_avatar = not show_avatar
            print(f"Avatar robot: {'ON' if show_avatar else 'OFF'}")

        elif key == ord("d"):
            show_distance = not show_distance
            print(f"Distancia: {'ON' if show_distance else 'OFF'}")

        elif key == ord("h"):
            show_help = not show_help
            print(f"Ayuda: {'ON' if show_help else 'OFF'}")

        elif key == ord("a"):
            new_state = not (show_skeleton and show_avatar and show_distance)
            show_skeleton = new_state
            show_avatar = new_state
            show_distance = new_state
            print(f"Todo: {'ON' if new_state else 'OFF'}")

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
            filename = f"captura_avatar_robot_solido_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(filename, combined)
            print(f"Captura guardada: {filename}")

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
    print("Programa finalizado correctamente.")