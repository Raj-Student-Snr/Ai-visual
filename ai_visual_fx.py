"""
=============================================================================
  AI Visual FX — Real-Time Glowing Energy Lines Between Hands
=============================================================================
  Uses OpenCV + MediaPipe to track two hands and render futuristic
  glowing energy arcs with animated particles between corresponding
  finger tips.

  Installation
  ------------
    pip install opencv-python mediapipe numpy

  Camera Index
  ------------
    If you use DroidCam / Iriun Webcam the virtual camera is usually
    index 0 or 1.  Change CAMERA_INDEX below if the wrong feed opens.

  Controls
  --------
    q / ESC   — quit
    1-5       — switch colour theme
    p         — pause / unpause
    +/-       — increase / decrease glow intensity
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
WINDOW_NAME  = "AI Visual FX"
MAX_HANDS    = 2
MIN_DETECTION_CONFIDENCE  = 0.7
MIN_TRACKING_CONFIDENCE   = 0.6

# Glow / rendering
GLOW_INTENSITY   = 1.0        # multiplier (adjust with +/-)
LINE_THICKNESS   = 2
GLOW_BLUR_SIZE   = (25, 25)   # Gaussian kernel for glow layer
PARTICLE_COUNT   = 8          # per line segment
PARTICLE_LIFETIME = 30        # frames

# Colour themes  (start_bgr, end_bgr)
THEMES = {
    1: ((255, 100, 255), (0,  255, 255)),   # pink  → yellow
    2: ((255, 50,  50),  (50, 255, 50)),     # blue  → green
    3: ((0,   200, 255), (200, 0,  255)),    # orange→ purple
    4: ((0,   255, 0),   (0,   0, 255)),     # green → red
    5: ((255, 255, 255), (255, 200, 100)),   # white → cyan
}
current_theme = 1

# Finger-tip landmark indices (MediaPipe hand model)
# Using raw ints so this works with every mediapipe version.
FINGER_TIPS = [4, 8, 12, 16, 20]   # thumb, index, middle, ring, pinky


# ── PARTICLE SYSTEM ────────────────────────────────────────────────────────
class Particle:
    """A tiny glowing dot that drifts along an energy line."""

    def __init__(self, x: float, y: float, color: tuple):
        self.x = x
        self.y = y
        self.vx = random.uniform(-1.5, 1.5)
        self.vy = random.uniform(-1.5, 1.5)
        self.color = color
        self.life = PARTICLE_LIFETIME
        self.radius = random.randint(2, 5)

    def update(self):
        self.x += self.vx
        self.y += self.vy
        self.life -= 1

    def alive(self) -> bool:
        return self.life > 0

    def draw(self, canvas: np.ndarray):
        alpha = max(self.life / PARTICLE_LIFETIME, 0.0)
        r = max(int(self.radius * alpha), 1)
        col = tuple(int(c * alpha) for c in self.color)
        cv2.circle(canvas, (int(self.x), int(self.y)), r, col, -1, cv2.LINE_AA)


# ── UTILITY FUNCTIONS ──────────────────────────────────────────────────────

def lerp_color(c1: tuple, c2: tuple, t: float) -> tuple:
    """Linearly interpolate between two BGR colours."""
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))


def get_landmark_px(landmark, w: int, h: int) -> tuple:
    """Convert normalised MediaPipe landmark to pixel coords."""
    return int(landmark.x * w), int(landmark.y * h)


def draw_gradient_line(canvas: np.ndarray,
                       pt1: tuple, pt2: tuple,
                       c1: tuple, c2: tuple,
                       thickness: int = 2,
                       segments: int = 20):
    """Draw a line with a smooth colour gradient from c1 to c2."""
    for i in range(segments):
        t0 = i / segments
        t1 = (i + 1) / segments
        x0 = int(pt1[0] + (pt2[0] - pt1[0]) * t0)
        y0 = int(pt1[1] + (pt2[1] - pt1[1]) * t0)
        x1 = int(pt1[0] + (pt2[0] - pt1[0]) * t1)
        y1 = int(pt1[1] + (pt2[1] - pt1[1]) * t1)
        col = lerp_color(c1, c2, t0)
        cv2.line(canvas, (x0, y0), (x1, y1), col, thickness, cv2.LINE_AA)


def draw_energy_arc(canvas: np.ndarray,
                    pt1: tuple, pt2: tuple,
                    c1: tuple, c2: tuple,
                    time_offset: float,
                    thickness: int = 2,
                    segments: int = 30):
    """Draw a wavy 'energy arc' between two points with animated wobble."""
    dx = pt2[0] - pt1[0]
    dy = pt2[1] - pt1[1]
    dist = math.hypot(dx, dy)
    if dist < 1:
        return

    # perpendicular direction for sine wobble
    perp_x = -dy / dist
    perp_y =  dx / dist

    amplitude = min(dist * 0.08, 25)  # adaptive wobble

    prev = pt1
    for i in range(1, segments + 1):
        t = i / segments
        # base position along the straight line
        bx = pt1[0] + dx * t
        by = pt1[1] + dy * t
        # sine wobble
        wave = math.sin(t * math.pi * 4 + time_offset) * amplitude * (1 - abs(2 * t - 1))
        px = int(bx + perp_x * wave)
        py = int(by + perp_y * wave)
        col = lerp_color(c1, c2, t)
        cv2.line(canvas, prev, (px, py), col, thickness, cv2.LINE_AA)
        prev = (px, py)


def draw_hand_landmarks_styled(canvas: np.ndarray, hand_landmarks,
                                w: int, h: int, color: tuple):
    """Draw subtle skeleton dots on a single hand."""
    for lm in hand_landmarks.landmark:
        cx, cy = get_landmark_px(lm, w, h)
        cv2.circle(canvas, (cx, cy), 3, color, -1, cv2.LINE_AA)


def spawn_particles(particles: list,
                    pt1: tuple, pt2: tuple,
                    c1: tuple, c2: tuple):
    """Spawn new particles along the line between pt1 and pt2."""
    for _ in range(PARTICLE_COUNT):
        t = random.random()
        px = pt1[0] + (pt2[0] - pt1[0]) * t
        py = pt1[1] + (pt2[1] - pt1[1]) * t
        col = lerp_color(c1, c2, t)
        particles.append(Particle(px, py, col))


def draw_single_hand_aura(canvas: np.ndarray, hand_landmarks,
                           w: int, h: int, color: tuple, time_offset: float):
    """When only one hand is detected, draw a pulsing aura around finger tips."""
    for tip_id in FINGER_TIPS:
        lm = hand_landmarks.landmark[tip_id]
        cx, cy = get_landmark_px(lm, w, h)
        # pulsing radius
        pulse = int(12 + 6 * math.sin(time_offset * 3 + tip_id))
        alpha_col = tuple(int(c * 0.6) for c in color)
        cv2.circle(canvas, (cx, cy), pulse, alpha_col, 2, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), pulse // 2, color, -1, cv2.LINE_AA)


def overlay_fps(frame: np.ndarray, fps: float):
    """Render an FPS counter on the top-left corner."""
    text = f"FPS: {fps:.1f}"
    cv2.putText(frame, text, (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 200), 2, cv2.LINE_AA)


def overlay_info(frame: np.ndarray, h: int, theme_id: int, paused: bool):
    """Render control hints at the bottom."""
    hints = f"Theme: {theme_id}  |  q/ESC: quit  |  1-5: theme  |  p: pause  |  +/-: glow"
    if paused:
        hints = "[PAUSED]  " + hints
    cv2.putText(frame, hints, (15, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)


# ── MAIN LOOP ──────────────────────────────────────────────────────────────

def main():
    global current_theme, GLOW_INTENSITY

    # -- Initialise MediaPipe Hands --
    # Support both legacy (mp.solutions) and new mediapipe versions.
    try:
        mp_hands = mp.solutions.hands
        hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=MAX_HANDS,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        )
        USE_LEGACY = True
    except AttributeError:
        # New mediapipe (>= 0.10.14) uses task-based API
        from mediapipe.tasks.python import vision as mp_vision
        from mediapipe.tasks.python import BaseOptions
        import urllib.request, os

        # Download hand_landmarker model if not present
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
            min_hand_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=MIN_TRACKING_CONFIDENCE,
        )
        hands = mp_vision.HandLandmarker.create_from_options(options)
        USE_LEGACY = False

    # -- Open camera --
    # Try DroidCam HTTP URL first, then fall back to device indices
    cap = None
    print(f"[INFO] Trying DroidCam URL: {DROIDCAM_URL}")
    test_cap = cv2.VideoCapture(DROIDCAM_URL)
    if test_cap.isOpened():
        ret, _ = test_cap.read()
        if ret:
            cap = test_cap
            print("[INFO] Connected via DroidCam URL!")
        else:
            test_cap.release()

    if cap is None:
        print("[INFO] URL failed, trying device indices 0–4 …")
        for idx in range(5):
            test_cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if test_cap.isOpened():
                ret, _ = test_cap.read()
                if ret:
                    cap = test_cap
                    print(f"[INFO] Opened camera at index {idx}")
                    break
                test_cap.release()

    if cap is None:
        print("[ERROR] No camera found!")
        print("        1. Make sure DroidCam is running on your phone")
        print(f"        2. Update DROIDCAM_URL in the script (current: {DROIDCAM_URL})")
        print("        3. Or connect a webcam and try again")
        return

    # Set resolution — 640×480 is widely supported by virtual cams
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    paused = False
    particles: list[Particle] = []
    prev_time = time.time()
    fps = 0.0
    frame_count = 0

    print("[INFO] Camera opened.  Press 'q' or ESC to quit.")

    while True:
        # ── Read frame ──────────────────────────────────────────────────
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Failed to read frame — retrying …")
            continue

        # Flip horizontally for mirror-like interaction
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # ── FPS calculation ─────────────────────────────────────────────
        frame_count += 1
        now = time.time()
        elapsed = now - prev_time
        if elapsed >= 0.5:
            fps = frame_count / elapsed
            frame_count = 0
            prev_time = now

        # ── Time offset for animations ──────────────────────────────────
        t_offset = time.time() % 1000  # keeps wobble / pulse smooth

        if paused:
            overlay_fps(frame, fps)
            overlay_info(frame, h, current_theme, paused)
            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('p'):
                paused = False
            elif key in (ord('q'), 27):
                break
            continue

        # ── Hand detection (RGB needed) ─────────────────────────────────
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        if USE_LEGACY:
            results = hands.process(rgb)
            hand_landmarks_list = results.multi_hand_landmarks or []
        else:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = hands.detect(mp_image)
            # Wrap into compatible objects
            hand_landmarks_list = []
            for hand_lms in result.hand_landmarks:
                # Create a simple wrapper so .landmark[i].x/.y works
                class _LM:
                    def __init__(self, lm):
                        self.x = lm.x
                        self.y = lm.y
                        self.z = lm.z
                class _Hand:
                    def __init__(self, lms):
                        self.landmark = [_LM(l) for l in lms]
                hand_landmarks_list.append(_Hand(hand_lms))

        # Canvas for glow layer (drawn separately, then blended)
        glow_canvas = np.zeros_like(frame, dtype=np.uint8)

        # ── Retrieve theme colours ──────────────────────────────────────
        c_start, c_end = THEMES.get(current_theme, THEMES[1])

        # ── Process detections ──────────────────────────────────────────
        if hand_landmarks_list:
            num_hands = len(hand_landmarks_list)

            # Draw skeleton dots for each hand
            for hand_lm in hand_landmarks_list:
                draw_hand_landmarks_styled(glow_canvas, hand_lm, w, h, (100, 100, 100))

            if num_hands == 2:
                # ── TWO HANDS: draw energy lines between matching tips ──
                lm0 = hand_landmarks_list[0]
                lm1 = hand_landmarks_list[1]

                for idx, tip_id in enumerate(FINGER_TIPS):
                    pt1 = get_landmark_px(lm0.landmark[tip_id], w, h)
                    pt2 = get_landmark_px(lm1.landmark[tip_id], w, h)

                    # Per-finger colour shift
                    t_col = idx / (len(FINGER_TIPS) - 1)
                    col_a = lerp_color(c_start, c_end, t_col)
                    col_b = lerp_color(c_end, c_start, t_col)

                    # Main gradient line
                    draw_gradient_line(glow_canvas, pt1, pt2,
                                       col_a, col_b, LINE_THICKNESS + 1, 25)

                    # Animated energy arc (offset per finger)
                    draw_energy_arc(glow_canvas, pt1, pt2,
                                    col_a, col_b,
                                    t_offset * 5 + idx * 1.3,
                                    LINE_THICKNESS, 35)

                    # Bright dots at endpoints
                    cv2.circle(glow_canvas, pt1, 6, col_a, -1, cv2.LINE_AA)
                    cv2.circle(glow_canvas, pt2, 6, col_b, -1, cv2.LINE_AA)

                    # Spawn particles every other frame to save CPU
                    if frame_count % 2 == 0:
                        spawn_particles(particles, pt1, pt2, col_a, col_b)

                # Also draw energy arcs between palms (wrist landmarks)
                wrist0 = get_landmark_px(lm0.landmark[0], w, h)
                wrist1 = get_landmark_px(lm1.landmark[0], w, h)
                draw_energy_arc(glow_canvas, wrist0, wrist1,
                                c_start, c_end, t_offset * 3, LINE_THICKNESS + 2, 40)

            elif num_hands == 1:
                # ── ONE HAND: pulsing aura on finger tips ───────────────
                draw_single_hand_aura(glow_canvas,
                                       hand_landmarks_list[0],
                                       w, h, c_start, t_offset)

        # ── Update & draw particles ─────────────────────────────────────
        alive_particles: list[Particle] = []
        for p in particles:
            p.update()
            if p.alive():
                p.draw(glow_canvas)
                alive_particles.append(p)
        particles = alive_particles

        # Cap particle list to avoid runaway memory
        if len(particles) > 600:
            particles = particles[-600:]

        # ── Glow post-processing ────────────────────────────────────────
        glow_blurred = cv2.GaussianBlur(glow_canvas, GLOW_BLUR_SIZE, 0)

        # Stack glow layers for extra bloom
        glow_combined = cv2.addWeighted(glow_canvas, 1.0,
                                         glow_blurred, GLOW_INTENSITY, 0)

        # Second wider blur for soft halo
        glow_wide = cv2.GaussianBlur(glow_combined, (45, 45), 0)
        glow_final = cv2.addWeighted(glow_combined, 1.0,
                                      glow_wide, 0.5 * GLOW_INTENSITY, 0)

        # ── Blend glow onto the original frame ──────────────────────────
        output = cv2.addWeighted(frame, 1.0, glow_final, 1.0, 0)

        # ── HUD overlays ────────────────────────────────────────────────
        overlay_fps(output, fps)
        overlay_info(output, h, current_theme, paused)

        # ── Display ─────────────────────────────────────────────────────
        cv2.imshow(WINDOW_NAME, output)

        # ── Keyboard input ──────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):          # quit
            break
        elif key == ord('p'):              # pause
            paused = True
        elif key in (ord('1'), ord('2'), ord('3'), ord('4'), ord('5')):
            current_theme = key - ord('0')
        elif key in (ord('+'), ord('=')):  # increase glow
            GLOW_INTENSITY = min(GLOW_INTENSITY + 0.2, 3.0)
        elif key in (ord('-'), ord('_')):  # decrease glow
            GLOW_INTENSITY = max(GLOW_INTENSITY - 0.2, 0.2)

    # ── Cleanup ─────────────────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print("[INFO] Application closed.")


if __name__ == "__main__":
    main()
