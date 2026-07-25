"""
=============================================================================
  Dragon Ball Z — Real-Time Energy Effects with Hand Tracking
=============================================================================
  A real-time anime-style energy effect system using OpenCV + MediaPipe.

  Features
  --------
    • Gesture detection  — charging, stretch beam, blast, single beam
    • Energy sphere       — pulsing glow between palms while charging
    • Beam / blast        — thick glowing beam with motion blur
    • Aura               — flickering flame-like glow around hands
    • Particle system    — inflow while charging, explosion on blast
    • Screen shake + flash on blast
    • FPS counter & state HUD

  Installation
  ------------
    pip install opencv-python mediapipe numpy

  Controls
  --------
    q / ESC   — quit
    c         — cycle energy colour
    r         — reset effects
    +/-       — glow intensity
=============================================================================
"""

import cv2
import math
import time
import random
import numpy as np
import mediapipe as mp

# ── CONFIG ──────────────────────────────────────────────────────────────────
DROIDCAM_URL = "http://192.168.0.185:4747/video"
WINDOW_NAME  = "DBZ Energy FX"
MAX_HANDS    = 2
MIN_DETECTION_CONF = 0.7
MIN_TRACKING_CONF  = 0.6

# Rendering
GLOW_INTENSITY   = 1.2
PROCESS_WIDTH    = 640          # resize for speed
PROCESS_HEIGHT   = 480

# Finger / palm landmark indices
WRIST          = 0
INDEX_MCP      = 5
MIDDLE_MCP     = 9
RING_MCP       = 13
PINKY_MCP      = 17
INDEX_TIP      = 8
MIDDLE_TIP     = 12
THUMB_TIP      = 4
FINGER_TIPS    = [4, 8, 12, 16, 20]

# Energy colour presets   (core_bgr, outer_bgr, name)
COLOUR_PRESETS = [
    ((255, 255, 255), (255, 180, 50),  "Kamehameha Blue"),    # blue outer
    ((255, 255, 255), (80,  255, 255), "Final Flash Yellow"),
    ((255, 255, 255), (120, 80,  255), "Galick Gun Purple"),
    ((255, 255, 255), (80,  255, 120), "Spirit Bomb Green"),
    ((255, 255, 255), (50,  50,  255), "Big Bang Red"),
]
current_colour = 0

# ── GESTURE STATES ──────────────────────────────────────────────────────────
STATE_IDLE      = "Idle"
STATE_CHARGING  = "Charging..."
STATE_READY     = "READY!"
STATE_BLAST     = "💥 BLAST!"
STATE_BEAM      = "⚡ BEAM!"
STATE_SINGLE    = "✋ Single Beam"


# ═══════════════════════════════════════════════════════════════════════════
#  PARTICLE CLASS
# ═══════════════════════════════════════════════════════════════════════════
class Particle:
    __slots__ = ("x", "y", "vx", "vy", "life", "max_life",
                 "radius", "color", "kind")

    def __init__(self, x, y, color, kind="default",
                 vx=None, vy=None, life=30, radius=None):
        self.x = x
        self.y = y
        self.vx = vx if vx is not None else random.uniform(-2, 2)
        self.vy = vy if vy is not None else random.uniform(-2, 2)
        self.life = life
        self.max_life = life
        self.radius = radius if radius else random.randint(2, 5)
        self.color = color
        self.kind = kind

    def update(self):
        self.x += self.vx
        self.y += self.vy
        self.life -= 1
        # gravity-ish for explosion particles
        if self.kind == "explosion":
            self.vy += 0.3
            self.vx *= 0.97

    def alive(self):
        return self.life > 0

    def draw(self, canvas):
        a = max(self.life / self.max_life, 0.0)
        r = max(int(self.radius * a), 1)
        col = tuple(int(c * a) for c in self.color)
        cv2.circle(canvas, (int(self.x), int(self.y)), r, col, -1, cv2.LINE_AA)


# ═══════════════════════════════════════════════════════════════════════════
#  BEAM CLASS  — a projectile that flies forward after a blast gesture
# ═══════════════════════════════════════════════════════════════════════════
class Beam:
    __slots__ = ("x", "y", "dx", "dy", "speed", "length",
                 "life", "core_col", "outer_col", "thickness")

    def __init__(self, x, y, dx, dy, speed, core_col, outer_col):
        self.x = x
        self.y = y
        norm = math.hypot(dx, dy) or 1
        self.dx = dx / norm
        self.dy = dy / norm
        self.speed = speed
        self.length = 120
        self.life = 40            # frames
        self.core_col = core_col
        self.outer_col = outer_col
        self.thickness = 18

    def update(self):
        self.x += self.dx * self.speed
        self.y += self.dy * self.speed
        self.life -= 1
        self.length = min(self.length + 8, 300)

    def alive(self):
        return self.life > 0

    def draw(self, canvas):
        a = max(self.life / 40, 0.3)
        x2 = int(self.x - self.dx * self.length)
        y2 = int(self.y - self.dy * self.length)
        x1, y1 = int(self.x), int(self.y)

        # outer glow
        outer = tuple(int(c * a) for c in self.outer_col)
        cv2.line(canvas, (x1, y1), (x2, y2), outer,
                 self.thickness + 16, cv2.LINE_AA)
        cv2.line(canvas, (x1, y1), (x2, y2), outer,
                 self.thickness + 8, cv2.LINE_AA)
        # core
        core = tuple(int(c * a) for c in self.core_col)
        cv2.line(canvas, (x1, y1), (x2, y2), core,
                 self.thickness, cv2.LINE_AA)
        # bright tip
        cv2.circle(canvas, (x1, y1), self.thickness + 4, core, -1, cv2.LINE_AA)


# ═══════════════════════════════════════════════════════════════════════════
#  HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def lm_px(landmark, w, h):
    """Landmark → pixel coords."""
    return int(landmark.x * w), int(landmark.y * h)


def palm_center(hand_lm, w, h):
    """Average of wrist + MCP landmarks → rough palm centre."""
    ids = [WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]
    xs = [hand_lm.landmark[i].x * w for i in ids]
    ys = [hand_lm.landmark[i].y * h for i in ids]
    return int(np.mean(xs)), int(np.mean(ys))


def hand_direction(hand_lm, w, h):
    """Unit vector from wrist → middle finger MCP (rough 'forward')."""
    wx, wy = lm_px(hand_lm.landmark[WRIST], w, h)
    mx, my = lm_px(hand_lm.landmark[MIDDLE_MCP], w, h)
    dx, dy = mx - wx, my - wy
    n = math.hypot(dx, dy) or 1
    return dx / n, dy / n


def lerp_color(c1, c2, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))


def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


# ── DRAWING FUNCTIONS ───────────────────────────────────────────────────────

def draw_energy_sphere(canvas, cx, cy, radius, core_col, outer_col, t_offset):
    """Pulsing energy ball at (cx, cy)."""
    # pulsing radius
    pulse = radius + int(6 * math.sin(t_offset * 8))
    # outer rings
    for i in range(4, 0, -1):
        r = pulse + i * 8
        a = 0.2 / i
        col = tuple(int(c * a) for c in outer_col)
        cv2.circle(canvas, (cx, cy), r, col, 2, cv2.LINE_AA)
    # main sphere (filled, semi-bright)
    cv2.circle(canvas, (cx, cy), pulse, outer_col, -1, cv2.LINE_AA)
    # bright core
    core_r = max(pulse // 2, 4)
    cv2.circle(canvas, (cx, cy), core_r, core_col, -1, cv2.LINE_AA)


def draw_energy_arc_between(canvas, p1, p2, c1, c2, t_offset, thickness=2):
    """Wavy arc between two points."""
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    dist = math.hypot(dx, dy)
    if dist < 1:
        return
    perp_x = -dy / dist
    perp_y =  dx / dist
    amp = min(dist * 0.10, 30)
    segs = 35
    prev = p1
    for i in range(1, segs + 1):
        t = i / segs
        bx = p1[0] + dx * t
        by = p1[1] + dy * t
        wave = math.sin(t * math.pi * 5 + t_offset) * amp * (1 - abs(2*t-1))
        px = int(bx + perp_x * wave)
        py = int(by + perp_y * wave)
        col = lerp_color(c1, c2, t)
        cv2.line(canvas, prev, (px, py), col, thickness, cv2.LINE_AA)
        prev = (px, py)


def draw_aura(canvas, cx, cy, base_radius, outer_col, t_offset):
    """Flickering flame-like aura around a point."""
    num_rays = 24
    for i in range(num_rays):
        angle = (2 * math.pi * i / num_rays) + t_offset * 2
        # flicker using noise
        flick = 0.5 + 0.5 * math.sin(angle * 3 + t_offset * 10 + i * 0.7)
        r_len = base_radius + int(flick * base_radius * 0.6)
        r_len += random.randint(-3, 3)

        x1 = int(cx + math.cos(angle) * base_radius * 0.5)
        y1 = int(cy + math.sin(angle) * base_radius * 0.5)
        x2 = int(cx + math.cos(angle) * r_len)
        y2 = int(cy + math.sin(angle) * r_len)

        a = flick * 0.8
        col = tuple(int(c * a) for c in outer_col)
        cv2.line(canvas, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)


def draw_charging_particles(particles_list, cx, cy, radius, outer_col):
    """Spawn particles flowing TOWARD the energy sphere centre."""
    for _ in range(6):
        angle = random.uniform(0, 2 * math.pi)
        spawn_r = radius + random.randint(40, 100)
        sx = cx + math.cos(angle) * spawn_r
        sy = cy + math.sin(angle) * spawn_r
        # velocity toward centre
        dx = cx - sx
        dy = cy - sy
        n = math.hypot(dx, dy) or 1
        speed = random.uniform(3, 6)
        vx = dx / n * speed
        vy = dy / n * speed
        col = lerp_color(outer_col, (255, 255, 255), random.uniform(0, 0.5))
        particles_list.append(Particle(sx, sy, col, "charge",
                                       vx=vx, vy=vy, life=25, radius=3))


def spawn_explosion(particles_list, cx, cy, color, count=60):
    """Burst explosion particles outward."""
    for _ in range(count):
        angle = random.uniform(0, 2 * math.pi)
        speed = random.uniform(4, 14)
        vx = math.cos(angle) * speed
        vy = math.sin(angle) * speed
        r = random.randint(3, 7)
        col = lerp_color(color, (255, 255, 255), random.uniform(0, 0.6))
        particles_list.append(Particle(cx, cy, col, "explosion",
                                       vx=vx, vy=vy, life=35, radius=r))


def draw_screen_flash(frame, intensity):
    """White additive flash that fades over frames."""
    if intensity <= 0:
        return frame
    overlay = np.full_like(frame, 255, dtype=np.uint8)
    alpha = min(intensity, 1.0)
    return cv2.addWeighted(frame, 1.0, overlay, alpha * 0.6, 0)


def apply_screen_shake(frame, shake_amount):
    """Translate the frame randomly to simulate screen shake."""
    if shake_amount <= 0:
        return frame
    sx = random.randint(-shake_amount, shake_amount)
    sy = random.randint(-shake_amount, shake_amount)
    M = np.float32([[1, 0, sx], [0, 1, sy]])
    return cv2.warpAffine(frame, M, (frame.shape[1], frame.shape[0]))


def draw_hud(frame, fps, state, colour_name, h):
    """FPS, state, and colour info."""
    # FPS — top left
    cv2.putText(frame, f"FPS: {fps:.0f}", (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 200), 2, cv2.LINE_AA)
    # State — top right
    state_col = {
        STATE_IDLE:     (150, 150, 150),
        STATE_CHARGING: (0, 200, 255),
        STATE_READY:    (0, 255, 100),
        STATE_BLAST:    (0, 100, 255),
        STATE_BEAM:     (255, 200, 50),
        STATE_SINGLE:   (255, 180, 100),
    }.get(state, (200, 200, 200))
    cv2.putText(frame, state, (frame.shape[1] - 280, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, state_col, 2, cv2.LINE_AA)
    # colour & controls — bottom
    hints = f"{colour_name}  |  q: quit  |  c: colour  |  r: reset"
    cv2.putText(frame, hints, (15, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)


# ── CHARGE BAR ──────────────────────────────────────────────────────────────

def draw_charge_bar(frame, charge, max_charge, w):
    """Draw a DBZ-style power charge bar at the top."""
    bar_w = 300
    bar_h = 16
    x0 = (w - bar_w) // 2
    y0 = 60
    fill = int(bar_w * min(charge / max_charge, 1.0))
    # background
    cv2.rectangle(frame, (x0, y0), (x0 + bar_w, y0 + bar_h),
                  (40, 40, 40), -1)
    # fill gradient
    if fill > 0:
        for i in range(fill):
            t = i / bar_w
            col = lerp_color((255, 180, 0), (0, 255, 255), t)
            cv2.line(frame, (x0 + i, y0), (x0 + i, y0 + bar_h), col, 1)
    # border
    cv2.rectangle(frame, (x0, y0), (x0 + bar_w, y0 + bar_h),
                  (200, 200, 200), 1)
    # label
    cv2.putText(frame, "POWER", (x0 - 60, y0 + 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    global current_colour, GLOW_INTENSITY

    # ── MediaPipe init ──────────────────────────────────────────────────
    try:
        mp_hands = mp.solutions.hands
        hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=MAX_HANDS,
            min_detection_confidence=MIN_DETECTION_CONF,
            min_tracking_confidence=MIN_TRACKING_CONF,
        )
        USE_LEGACY = True
    except AttributeError:
        from mediapipe.tasks.python import vision as mp_vision
        from mediapipe.tasks.python import BaseOptions
        import urllib.request, os

        MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
        if not os.path.exists(MODEL_PATH):
            MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
                         "hand_landmarker/hand_landmarker/float16/latest/"
                         "hand_landmarker.task")
            print("[INFO] Downloading hand_landmarker model …")
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
            print("[INFO] Model downloaded.")

        options = mp_vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=MAX_HANDS,
            min_hand_detection_confidence=MIN_DETECTION_CONF,
            min_hand_presence_confidence=MIN_TRACKING_CONF,
        )
        hands = mp_vision.HandLandmarker.create_from_options(options)
        USE_LEGACY = False

    # ── Camera init ─────────────────────────────────────────────────────
    cap = None
    print(f"[INFO] Trying DroidCam URL: {DROIDCAM_URL}")
    test = cv2.VideoCapture(DROIDCAM_URL)
    if test.isOpened():
        ret, _ = test.read()
        if ret:
            cap = test
            print("[INFO] Connected via DroidCam URL!")
        else:
            test.release()

    if cap is None:
        print("[INFO] URL failed, trying device indices 0–4 …")
        for idx in range(5):
            test = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if test.isOpened():
                ret, _ = test.read()
                if ret:
                    cap = test
                    print(f"[INFO] Opened camera at index {idx}")
                    break
                test.release()

    if cap is None:
        print("[ERROR] No camera found!")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, PROCESS_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, PROCESS_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)

    # ── State variables ─────────────────────────────────────────────────
    particles: list = []
    beams: list = []
    state = STATE_IDLE
    charge = 0.0
    max_charge = 100.0
    flash_intensity = 0.0
    shake_amount = 0
    prev_palm_dist = None        # for detecting blast (sudden push)
    prev_palm_centers = None     # for velocity detection

    prev_time = time.time()
    fps = 0.0
    frame_count = 0

    print("[INFO] Camera opened.  Press 'q' or ESC to quit.")

    # ════════════════════════════════════════════════════════════════════
    #  MAIN LOOP
    # ════════════════════════════════════════════════════════════════════
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (PROCESS_WIDTH, PROCESS_HEIGHT))
        h, w, _ = frame.shape

        # FPS
        frame_count += 1
        now = time.time()
        elapsed = now - prev_time
        if elapsed >= 0.5:
            fps = frame_count / elapsed
            frame_count = 0
            prev_time = now

        t_off = time.time() % 1000

        # ── Hand detection ──────────────────────────────────────────────
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if USE_LEGACY:
            res = hands.process(rgb)
            hand_list = res.multi_hand_landmarks or []
        else:
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = hands.detect(mp_img)
            hand_list = []
            for hlms in res.hand_landmarks:
                class _LM:
                    def __init__(self, l):
                        self.x, self.y, self.z = l.x, l.y, l.z
                class _H:
                    def __init__(self, ls):
                        self.landmark = [_LM(l) for l in ls]
                hand_list.append(_H(hlms))

        # ── Glow canvas ────────────────────────────────────────────────
        glow = np.zeros_like(frame, dtype=np.uint8)

        core_col, outer_col, col_name = COLOUR_PRESETS[current_colour]

        # ── Gesture logic ───────────────────────────────────────────────
        num_hands = len(hand_list)
        new_state = STATE_IDLE

        if num_hands == 2:
            p0 = palm_center(hand_list[0], w, h)
            p1 = palm_center(hand_list[1], w, h)
            mid = ((p0[0] + p1[0]) // 2, (p0[1] + p1[1]) // 2)
            dist = distance(p0, p1)

            # Direction for blast detection
            d0 = hand_direction(hand_list[0], w, h)
            d1 = hand_direction(hand_list[1], w, h)

            # Detect velocity (palm distance change per frame)
            velocity = 0
            if prev_palm_dist is not None:
                velocity = dist - prev_palm_dist
            prev_palm_dist = dist

            # Detect forward push (both hands move in same direction fast)
            forward_push = False
            if prev_palm_centers is not None:
                move0 = distance(p0, prev_palm_centers[0])
                move1 = distance(p1, prev_palm_centers[1])
                if move0 > 15 and move1 > 15:
                    forward_push = True
            prev_palm_centers = (p0, p1)

            if dist < 200:
                # ── CHARGING ────────────────────────────────────────────
                new_state = STATE_CHARGING
                charge = min(charge + 2.0, max_charge)
                sphere_r = max(15, int(40 - dist * 0.12))

                draw_energy_sphere(glow, mid[0], mid[1], sphere_r,
                                   core_col, outer_col, t_off)
                draw_aura(glow, mid[0], mid[1], sphere_r + 15,
                          outer_col, t_off)

                # Energy arcs between finger tips
                for tip_id in FINGER_TIPS:
                    tp0 = lm_px(hand_list[0].landmark[tip_id], w, h)
                    tp1 = lm_px(hand_list[1].landmark[tip_id], w, h)
                    draw_energy_arc_between(glow, tp0, tp1,
                                            outer_col, core_col,
                                            t_off * 5 + tip_id, 2)

                # Charging particles
                if frame_count % 2 == 0:
                    draw_charging_particles(particles, mid[0], mid[1],
                                            sphere_r, outer_col)

                if charge >= max_charge:
                    new_state = STATE_READY

            elif dist >= 200 and dist < 400:
                # ── STRETCH BEAM ────────────────────────────────────────
                new_state = STATE_BEAM
                for tip_id in FINGER_TIPS:
                    tp0 = lm_px(hand_list[0].landmark[tip_id], w, h)
                    tp1 = lm_px(hand_list[1].landmark[tip_id], w, h)
                    draw_energy_arc_between(glow, tp0, tp1,
                                            outer_col, core_col,
                                            t_off * 6 + tip_id, 3)

                # Draw stretch beam core between palms
                cv2.line(glow, p0, p1, outer_col, 6, cv2.LINE_AA)
                cv2.line(glow, p0, p1, core_col, 3, cv2.LINE_AA)
                draw_aura(glow, p0[0], p0[1], 25, outer_col, t_off)
                draw_aura(glow, p1[0], p1[1], 25, outer_col, t_off)

            if forward_push and charge >= 30:
                # ── BLAST ───────────────────────────────────────────────
                new_state = STATE_BLAST
                avg_dx = (d0[0] + d1[0]) / 2
                avg_dy = (d0[1] + d1[1]) / 2
                beam = Beam(mid[0], mid[1], avg_dx, avg_dy,
                            18, core_col, outer_col)
                beams.append(beam)

                spawn_explosion(particles, mid[0], mid[1], outer_col, 80)
                flash_intensity = 0.8
                shake_amount = 12
                charge = max(charge - 40, 0)

        elif num_hands == 1:
            # ── SINGLE HAND BEAM ────────────────────────────────────────
            new_state = STATE_SINGLE
            p = palm_center(hand_list[0], w, h)
            d = hand_direction(hand_list[0], w, h)

            # Aura on hand
            draw_aura(glow, p[0], p[1], 35, outer_col, t_off)

            # Small sphere at palm
            draw_energy_sphere(glow, p[0], p[1], 12, core_col, outer_col, t_off)

            # Glow dots on finger tips
            for tip_id in FINGER_TIPS:
                tp = lm_px(hand_list[0].landmark[tip_id], w, h)
                cv2.circle(glow, tp, 6, outer_col, -1, cv2.LINE_AA)
                cv2.circle(glow, tp, 3, core_col, -1, cv2.LINE_AA)

            prev_palm_dist = None
            prev_palm_centers = None

        else:
            # No hands
            charge = max(charge - 1.0, 0)
            prev_palm_dist = None
            prev_palm_centers = None

        state = new_state

        # ── Update beams ────────────────────────────────────────────────
        alive_beams = []
        for b in beams:
            b.update()
            if b.alive():
                b.draw(glow)
                # trailing particles
                if frame_count % 2 == 0:
                    px = b.x + random.randint(-10, 10)
                    py = b.y + random.randint(-10, 10)
                    particles.append(Particle(px, py, b.outer_col, "explosion",
                                              vx=random.uniform(-2, 2),
                                              vy=random.uniform(-2, 2),
                                              life=12, radius=3))
                alive_beams.append(b)
        beams = alive_beams

        # ── Update particles ────────────────────────────────────────────
        alive_p = []
        for p in particles:
            p.update()
            if p.alive():
                p.draw(glow)
                alive_p.append(p)
        particles = alive_p
        if len(particles) > 800:
            particles = particles[-800:]

        # ── Glow compositing ────────────────────────────────────────────
        blur1 = cv2.GaussianBlur(glow, (25, 25), 0)
        combined = cv2.addWeighted(glow, 1.0, blur1, GLOW_INTENSITY, 0)
        blur2 = cv2.GaussianBlur(combined, (45, 45), 0)
        glow_final = cv2.addWeighted(combined, 1.0,
                                      blur2, 0.5 * GLOW_INTENSITY, 0)

        output = cv2.addWeighted(frame, 1.0, glow_final, 1.0, 0)

        # ── Screen flash ────────────────────────────────────────────────
        if flash_intensity > 0:
            output = draw_screen_flash(output, flash_intensity)
            flash_intensity -= 0.12

        # ── Screen shake ────────────────────────────────────────────────
        if shake_amount > 0:
            output = apply_screen_shake(output, shake_amount)
            shake_amount = max(shake_amount - 2, 0)

        # ── HUD ─────────────────────────────────────────────────────────
        draw_hud(output, fps, state, col_name, h)
        if charge > 0:
            draw_charge_bar(output, charge, max_charge, w)

        # ── Display ─────────────────────────────────────────────────────
        cv2.imshow(WINDOW_NAME, output)

        # ── Keyboard ────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key == ord('c'):
            current_colour = (current_colour + 1) % len(COLOUR_PRESETS)
        elif key == ord('r'):
            particles.clear()
            beams.clear()
            charge = 0
            flash_intensity = 0
            shake_amount = 0
        elif key in (ord('+'), ord('=')):
            GLOW_INTENSITY = min(GLOW_INTENSITY + 0.2, 3.0)
        elif key in (ord('-'), ord('_')):
            GLOW_INTENSITY = max(GLOW_INTENSITY - 0.2, 0.2)

    # ── Cleanup ─────────────────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()
    if USE_LEGACY:
        hands.close()
    print("[INFO] Application closed.")


if __name__ == "__main__":
    main()
