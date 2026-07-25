"""
=============================================================================
  MULTI-ANIME POWER SYSTEM — Real-Time Hand-Tracked VFX
=============================================================================
  6 anime power modes triggered by hand gestures + keyboard:

    1 — Dragon Ball Z     (energy sphere, beam blast, aura)
    2 — Naruto            (Rasengan spiral, chakra flow)
    3 — Demon Slayer      (water / fire breathing arcs)
    4 — Jujutsu Kaisen    (cursed energy, glitch distortion)
    5 — One Piece         (Haki black lightning, sparks)
    6 — Attack on Titan   (shockwave rings, steam)

  Installation
  ------------
    pip install opencv-python mediapipe numpy

  Controls
  --------
    1–6       switch power mode
    c         cycle sub-colour
    r         reset all effects
    q / ESC   quit
    +/-       glow intensity
=============================================================================
"""

import cv2
import math
import time
import random
import numpy as np
import mediapipe as mp

# ═══════════════════════════════════════════════════════════════════════════
#  CONFIG
# ═══════════════════════════════════════════════════════════════════════════
DROIDCAM_URL   = "http://192.168.0.185:4747/video"
WINDOW_NAME    = "Anime Powers"
MAX_HANDS      = 2
DET_CONF       = 0.7
TRK_CONF       = 0.6
W, H           = 640, 480
GLOW           = 1.2

# Landmark IDs
WRIST      = 0
IDX_MCP    = 5
MID_MCP    = 9
RING_MCP   = 13
PINK_MCP   = 17
THUMB_TIP  = 4
IDX_TIP    = 8
MID_TIP    = 12
RING_TIP   = 16
PINK_TIP   = 20
TIPS       = [4, 8, 12, 16, 20]

# ═══════════════════════════════════════════════════════════════════════════
#  COLOUR PALETTES PER MODE
# ═══════════════════════════════════════════════════════════════════════════
PALETTES = {
    1: [  # DBZ
        ("Kamehameha",   (255, 200, 80),  (255, 140, 0)),
        ("Final Flash",  (80, 255, 255),  (0, 200, 255)),
        ("Spirit Bomb",  (120, 255, 120), (0, 200, 100)),
    ],
    2: [  # Naruto
        ("Rasengan",     (255, 200, 100), (255, 130, 30)),
        ("Chidori",      (255, 255, 255), (255, 200, 50)),
        ("Bijuu Bomb",   (80, 50, 200),   (120, 0, 255)),
    ],
    3: [  # Demon Slayer
        ("Water",        (255, 180, 80),  (255, 120, 0)),
        ("Fire",         (60, 120, 255),  (0, 80, 255)),
        ("Thunder",      (100, 255, 255), (0, 200, 255)),
    ],
    4: [  # Jujutsu Kaisen
        ("Cursed",       (180, 50, 120),  (120, 0, 80)),
        ("Malevolent",   (80, 0, 160),    (40, 0, 100)),
        ("Reverse",      (200, 200, 100), (150, 150, 0)),
    ],
    5: [  # One Piece
        ("Haki",         (80, 80, 80),    (30, 30, 30)),
        ("Conqueror",    (150, 50, 200),  (100, 0, 150)),
        ("Lightning",    (255, 255, 200), (200, 200, 100)),
    ],
    6: [  # AoT
        ("Titan Steam",  (150, 200, 255), (100, 150, 200)),
        ("Colossal",     (80, 140, 255),  (20, 60, 200)),
        ("Rumbling",     (120, 160, 200), (60, 80, 120)),
    ],
}

MODE_NAMES = {
    1: "DRAGON BALL Z",
    2: "NARUTO",
    3: "DEMON SLAYER",
    4: "JUJUTSU KAISEN",
    5: "ONE PIECE",
    6: "ATTACK ON TITAN",
}


# ═══════════════════════════════════════════════════════════════════════════
#  PARTICLE
# ═══════════════════════════════════════════════════════════════════════════
class Particle:
    __slots__ = ("x", "y", "vx", "vy", "life", "ml", "r", "col", "kind")

    def __init__(self, x, y, col, kind="d", vx=None, vy=None,
                 life=28, radius=None):
        self.x  = float(x)
        self.y  = float(y)
        self.vx = vx if vx is not None else random.uniform(-2, 2)
        self.vy = vy if vy is not None else random.uniform(-2, 2)
        self.life = life
        self.ml   = life
        self.r    = radius or random.randint(2, 5)
        self.col  = col
        self.kind = kind

    def update(self):
        self.x += self.vx
        self.y += self.vy
        self.life -= 1
        if self.kind == "exp":
            self.vy += 0.25
            self.vx *= 0.97
        elif self.kind == "steam":
            self.vy -= 0.4           # floats up
            self.vx *= 0.95

    def alive(self): return self.life > 0

    def draw(self, c):
        a = max(self.life / self.ml, 0.0)
        r = max(int(self.r * a), 1)
        col = tuple(int(v * a) for v in self.col)
        cv2.circle(c, (int(self.x), int(self.y)), r, col, -1, cv2.LINE_AA)


# ═══════════════════════════════════════════════════════════════════════════
#  SHOCKWAVE RING (AoT)
# ═══════════════════════════════════════════════════════════════════════════
class ShockwaveRing:
    __slots__ = ("cx", "cy", "radius", "max_r", "speed", "col", "thick")

    def __init__(self, cx, cy, col, speed=12, max_r=300):
        self.cx    = cx
        self.cy    = cy
        self.radius = 10
        self.max_r  = max_r
        self.speed  = speed
        self.col    = col
        self.thick  = 4

    def update(self):
        self.radius += self.speed
        self.speed  *= 0.97

    def alive(self): return self.radius < self.max_r

    def draw(self, c):
        a = max(1.0 - self.radius / self.max_r, 0.0)
        col = tuple(int(v * a) for v in self.col)
        t = max(int(self.thick * a), 1)
        cv2.circle(c, (self.cx, self.cy), int(self.radius), col,
                   t, cv2.LINE_AA)


# ═══════════════════════════════════════════════════════════════════════════
#  BEAM (DBZ / general)
# ═══════════════════════════════════════════════════════════════════════════
class Beam:
    __slots__ = ("x", "y", "dx", "dy", "spd", "length",
                 "life", "cc", "oc", "th")

    def __init__(self, x, y, dx, dy, spd, cc, oc):
        n = math.hypot(dx, dy) or 1
        self.x, self.y = float(x), float(y)
        self.dx, self.dy = dx / n, dy / n
        self.spd    = spd
        self.length = 100
        self.life   = 40
        self.cc, self.oc = cc, oc
        self.th = 16

    def update(self):
        self.x += self.dx * self.spd
        self.y += self.dy * self.spd
        self.life -= 1
        self.length = min(self.length + 10, 320)

    def alive(self): return self.life > 0

    def draw(self, c):
        a = max(self.life / 40, 0.3)
        x1, y1 = int(self.x), int(self.y)
        x2 = int(self.x - self.dx * self.length)
        y2 = int(self.y - self.dy * self.length)
        oc = tuple(int(v * a) for v in self.oc)
        cc = tuple(int(v * a) for v in self.cc)
        cv2.line(c, (x1, y1), (x2, y2), oc, self.th + 14, cv2.LINE_AA)
        cv2.line(c, (x1, y1), (x2, y2), oc, self.th + 6,  cv2.LINE_AA)
        cv2.line(c, (x1, y1), (x2, y2), cc, self.th,       cv2.LINE_AA)
        cv2.circle(c, (x1, y1), self.th + 4, cc, -1, cv2.LINE_AA)


# ═══════════════════════════════════════════════════════════════════════════
#  GEOMETRY HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def lm_px(lm, w, h):
    return int(lm.x * w), int(lm.y * h)

def palm_ctr(hl, w, h):
    ids = [WRIST, IDX_MCP, MID_MCP, RING_MCP, PINK_MCP]
    xs = [hl.landmark[i].x * w for i in ids]
    ys = [hl.landmark[i].y * h for i in ids]
    return int(np.mean(xs)), int(np.mean(ys))

def hand_dir(hl, w, h):
    wx, wy = lm_px(hl.landmark[WRIST], w, h)
    mx, my = lm_px(hl.landmark[MID_MCP], w, h)
    dx, dy = mx - wx, my - wy
    n = math.hypot(dx, dy) or 1
    return dx / n, dy / n

def dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def lerp(c1, c2, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))

def midpoint(a, b):
    return ((a[0]+b[0])//2, (a[1]+b[1])//2)


# ═══════════════════════════════════════════════════════════════════════════
#  DRAWING PRIMITIVES
# ═══════════════════════════════════════════════════════════════════════════

def draw_sphere(cv, cx, cy, r, cc, oc, t):
    """Pulsing energy sphere."""
    pr = r + int(5 * math.sin(t * 8))
    for i in range(4, 0, -1):
        ri = pr + i * 7
        a = 0.25 / i
        cv2.circle(cv, (cx, cy), ri, tuple(int(v*a) for v in oc),
                   2, cv2.LINE_AA)
    cv2.circle(cv, (cx, cy), pr, oc, -1, cv2.LINE_AA)
    cv2.circle(cv, (cx, cy), max(pr//2, 3), cc, -1, cv2.LINE_AA)


def draw_aura(cv, cx, cy, br, col, t, rays=22):
    """Flickering flame aura."""
    for i in range(rays):
        ang = 2 * math.pi * i / rays + t * 2
        f = 0.5 + 0.5 * math.sin(ang * 3 + t * 10 + i * 0.7)
        rl = br + int(f * br * 0.55) + random.randint(-3, 3)
        x1 = int(cx + math.cos(ang) * br * 0.4)
        y1 = int(cy + math.sin(ang) * br * 0.4)
        x2 = int(cx + math.cos(ang) * rl)
        y2 = int(cy + math.sin(ang) * rl)
        c = tuple(int(v * f * 0.8) for v in col)
        cv2.line(cv, (x1, y1), (x2, y2), c, 2, cv2.LINE_AA)


def draw_arc(cv, p1, p2, c1, c2, t, th=2, segs=30):
    """Wavy energy arc."""
    dx, dy = p2[0]-p1[0], p2[1]-p1[1]
    d = math.hypot(dx, dy)
    if d < 1: return
    px, py = -dy/d, dx/d
    amp = min(d * 0.10, 28)
    prev = p1
    for i in range(1, segs+1):
        s = i / segs
        bx = p1[0] + dx * s
        by = p1[1] + dy * s
        w = math.sin(s * math.pi * 5 + t) * amp * (1-abs(2*s-1))
        nx = int(bx + px * w)
        ny = int(by + py * w)
        cv2.line(cv, prev, (nx, ny), lerp(c1, c2, s), th, cv2.LINE_AA)
        prev = (nx, ny)


def charge_particles(pl, cx, cy, r, col):
    """Inflow particles toward centre."""
    for _ in range(5):
        a = random.uniform(0, 2*math.pi)
        sr = r + random.randint(40, 90)
        sx = cx + math.cos(a) * sr
        sy = cy + math.sin(a) * sr
        dx, dy = cx - sx, cy - sy
        n = math.hypot(dx, dy) or 1
        sp = random.uniform(3, 6)
        c = lerp(col, (255,255,255), random.uniform(0, 0.4))
        pl.append(Particle(sx, sy, c, "ch", vx=dx/n*sp, vy=dy/n*sp,
                           life=22, radius=3))


def explode(pl, cx, cy, col, cnt=60):
    for _ in range(cnt):
        a = random.uniform(0, 2*math.pi)
        sp = random.uniform(4, 14)
        c = lerp(col, (255,255,255), random.uniform(0, 0.5))
        pl.append(Particle(cx, cy, c, "exp",
                           vx=math.cos(a)*sp, vy=math.sin(a)*sp,
                           life=32, radius=random.randint(3, 7)))


def steam_burst(pl, cx, cy, col, cnt=30):
    for _ in range(cnt):
        sx = cx + random.randint(-30, 30)
        sy = cy + random.randint(-10, 10)
        c = lerp(col, (200, 200, 200), random.uniform(0, 0.6))
        pl.append(Particle(sx, sy, c, "steam",
                           vx=random.uniform(-1.5, 1.5),
                           vy=random.uniform(-3, -1),
                           life=40, radius=random.randint(4, 9)))


# ═══════════════════════════════════════════════════════════════════════════
#  MODE-SPECIFIC RENDERERS
# ═══════════════════════════════════════════════════════════════════════════

# ── 1. DRAGON BALL Z ────────────────────────────────────────────────────
def render_dbz(glow, hands_list, w, h, t, cc, oc, particles, beams,
               state, prev_dist, prev_centers, charge, fc):
    nh = len(hands_list)
    new_state = "Idle"

    if nh == 2:
        p0 = palm_ctr(hands_list[0], w, h)
        p1 = palm_ctr(hands_list[1], w, h)
        mid = midpoint(p0, p1)
        d = dist(p0, p1)
        d0 = hand_dir(hands_list[0], w, h)
        d1 = hand_dir(hands_list[1], w, h)

        vel = 0
        if prev_dist[0] is not None:
            vel = d - prev_dist[0]
        prev_dist[0] = d

        fwd = False
        if prev_centers[0] is not None:
            m0 = dist(p0, prev_centers[0][0])
            m1 = dist(p1, prev_centers[0][1])
            if m0 > 15 and m1 > 15:
                fwd = True
        prev_centers[0] = (p0, p1)

        if d < 200:
            new_state = "DBZ Charging"
            charge[0] = min(charge[0] + 2.5, 100)
            sr = max(15, int(40 - d * 0.12))
            draw_sphere(glow, mid[0], mid[1], sr, cc, oc, t)
            draw_aura(glow, mid[0], mid[1], sr + 18, oc, t)
            for tip in TIPS:
                a = lm_px(hands_list[0].landmark[tip], w, h)
                b = lm_px(hands_list[1].landmark[tip], w, h)
                draw_arc(glow, a, b, oc, cc, t*5+tip, 2)
            if fc % 2 == 0:
                charge_particles(particles, mid[0], mid[1], sr, oc)
            if charge[0] >= 100:
                new_state = "DBZ READY!"
        elif d < 400:
            new_state = "DBZ Beam"
            cv2.line(glow, p0, p1, oc, 6, cv2.LINE_AA)
            cv2.line(glow, p0, p1, cc, 3, cv2.LINE_AA)
            for tip in TIPS:
                a = lm_px(hands_list[0].landmark[tip], w, h)
                b = lm_px(hands_list[1].landmark[tip], w, h)
                draw_arc(glow, a, b, oc, cc, t*6+tip, 2)

        if fwd and charge[0] >= 25:
            new_state = "DBZ BLAST!"
            adx = (d0[0]+d1[0])/2
            ady = (d0[1]+d1[1])/2
            beams.append(Beam(mid[0], mid[1], adx, ady, 20, cc, oc))
            explode(particles, mid[0], mid[1], oc, 70)
            charge[0] = max(charge[0]-40, 0)
            return new_state, 0.8, 12

    elif nh == 1:
        new_state = "DBZ Aura"
        p = palm_ctr(hands_list[0], w, h)
        draw_aura(glow, p[0], p[1], 35, oc, t)
        draw_sphere(glow, p[0], p[1], 12, cc, oc, t)
        for tip in TIPS:
            tp = lm_px(hands_list[0].landmark[tip], w, h)
            cv2.circle(glow, tp, 5, oc, -1, cv2.LINE_AA)
    else:
        charge[0] = max(charge[0]-1, 0)
        prev_dist[0] = None
        prev_centers[0] = None

    return new_state, 0, 0


# ── 2. NARUTO (RASENGAN) ───────────────────────────────────────────────
def render_naruto(glow, hands_list, w, h, t, cc, oc, particles, fc):
    nh = len(hands_list)
    state = "Idle"

    if nh >= 1:
        p = palm_ctr(hands_list[0], w, h)
        state = "Rasengan!"

        # Rotating spiral
        num_arms = 4
        base_r = 28 + int(4 * math.sin(t * 6))
        for arm in range(num_arms):
            offset = (2 * math.pi * arm / num_arms) + t * 12
            prev_pt = p
            for j in range(1, 20):
                s = j / 19
                r = base_r * s
                ang = offset + s * math.pi * 3
                nx = int(p[0] + math.cos(ang) * r)
                ny = int(p[1] + math.sin(ang) * r)
                col = lerp(cc, oc, s)
                cv2.line(glow, prev_pt, (nx, ny), col, 2, cv2.LINE_AA)
                prev_pt = (nx, ny)

        # Core sphere
        draw_sphere(glow, p[0], p[1], 14, cc, oc, t)

        # Outer ring
        ring_r = base_r + 8
        cv2.circle(glow, p, ring_r, oc, 2, cv2.LINE_AA)

        # Spiral particles
        if fc % 3 == 0:
            for _ in range(4):
                a = random.uniform(0, 2*math.pi)
                sr = random.randint(35, 60)
                sx = p[0] + math.cos(a) * sr
                sy = p[1] + math.sin(a) * sr
                tang_x = -math.sin(a) * 4 + (p[0]-sx) * 0.05
                tang_y =  math.cos(a) * 4 + (p[1]-sy) * 0.05
                c = lerp(oc, (255,255,255), random.uniform(0, 0.3))
                particles.append(Particle(sx, sy, c, "ch",
                                          vx=tang_x, vy=tang_y,
                                          life=18, radius=2))

    if nh == 2:
        state = "Rasengan Barrage!"
        p2 = palm_ctr(hands_list[1], w, h)
        base_r2 = 22 + int(3 * math.sin(t * 7))
        for arm in range(4):
            off = (2*math.pi*arm/4) + t*14
            prev_pt = p2
            for j in range(1, 16):
                s = j / 15
                r = base_r2 * s
                ang = off + s * math.pi * 3
                nx = int(p2[0] + math.cos(ang) * r)
                ny = int(p2[1] + math.sin(ang) * r)
                cv2.line(glow, prev_pt, (nx, ny), lerp(cc, oc, s),
                         2, cv2.LINE_AA)
                prev_pt = (nx, ny)
        draw_sphere(glow, p2[0], p2[1], 10, cc, oc, t)

    return state


# ── 3. DEMON SLAYER ─────────────────────────────────────────────────────
def render_demon_slayer(glow, hands_list, w, h, t, cc, oc, particles, fc):
    nh = len(hands_list)
    state = "Idle"

    if nh >= 1:
        p = palm_ctr(hands_list[0], w, h)
        d = hand_dir(hands_list[0], w, h)
        state = "Breathing Form!"

        # Flowing arcs — multiple sine-wave slashes
        for wave_i in range(3):
            offset = wave_i * 0.8 + t * 4
            length = 180
            segs = 40
            perp_x, perp_y = -d[1], d[0]
            amp = 35 + wave_i * 10
            prev_pt = p
            for i in range(1, segs+1):
                s = i / segs
                bx = p[0] + d[0] * length * s
                by = p[1] + d[1] * length * s
                wave = math.sin(s * math.pi * 3 + offset) * amp * s
                nx = int(bx + perp_x * wave)
                ny = int(by + perp_y * wave)
                col = lerp(cc, oc, s)
                th = max(int(3 * (1-s)), 1)
                cv2.line(glow, prev_pt, (nx, ny), col, th, cv2.LINE_AA)
                prev_pt = (nx, ny)

        # Trailing particles
        if fc % 3 == 0:
            for _ in range(4):
                sx = p[0] + d[0]*random.randint(20,100) + random.randint(-20,20)
                sy = p[1] + d[1]*random.randint(20,100) + random.randint(-20,20)
                c = lerp(oc, (255,255,255), random.uniform(0, 0.4))
                particles.append(Particle(sx, sy, c, "d",
                                          vx=random.uniform(-1,1),
                                          vy=random.uniform(-1,1),
                                          life=20, radius=3))

    if nh == 2:
        state = "Dual Breathing!"
        p2 = palm_ctr(hands_list[1], w, h)
        d2 = hand_dir(hands_list[1], w, h)
        for wave_i in range(2):
            offset = wave_i * 1.0 + t * 5
            length = 150
            segs = 35
            perp_x, perp_y = -d2[1], d2[0]
            amp = 30 + wave_i * 12
            prev_pt = p2
            for i in range(1, segs+1):
                s = i / segs
                bx = p2[0] + d2[0] * length * s
                by = p2[1] + d2[1] * length * s
                wave = math.sin(s*math.pi*3 + offset) * amp * s
                nx = int(bx + perp_x * wave)
                ny = int(by + perp_y * wave)
                cv2.line(glow, prev_pt, (nx, ny), lerp(oc, cc, s),
                         max(int(3*(1-s)),1), cv2.LINE_AA)
                prev_pt = (nx, ny)

    return state


# ── 4. JUJUTSU KAISEN ──────────────────────────────────────────────────
def render_jjk(glow, frame, hands_list, w, h, t, cc, oc, particles, fc):
    nh = len(hands_list)
    state = "Idle"

    if nh >= 1:
        p = palm_ctr(hands_list[0], w, h)
        state = "Cursed Energy"

        # Dark aura — thicker, more chaotic
        draw_aura(glow, p[0], p[1], 50, oc, t, rays=30)

        # Glitch distortion — shift a region of the frame
        r = 60
        x1c = max(p[0]-r, 0)
        y1c = max(p[1]-r, 0)
        x2c = min(p[0]+r, w)
        y2c = min(p[1]+r, h)
        if x2c > x1c and y2c > y1c:
            region = frame[y1c:y2c, x1c:x2c].copy()
            # wave distortion
            rows = region.shape[0]
            for row in range(0, rows, 2):
                shift = int(6 * math.sin(row * 0.3 + t * 15))
                region[row] = np.roll(region[row], shift, axis=0)
            frame[y1c:y2c, x1c:x2c] = region

        # Dark energy rings
        for i in range(3):
            ring_r = 20 + i * 15 + int(5 * math.sin(t * 6 + i))
            a = 0.6 - i * 0.15
            col = tuple(int(v * a) for v in oc)
            cv2.circle(glow, p, ring_r, col, 2, cv2.LINE_AA)

        # Cursed sparks
        if fc % 2 == 0:
            for _ in range(3):
                ang = random.uniform(0, 2*math.pi)
                sr = random.randint(20, 50)
                sx = p[0] + int(math.cos(ang)*sr)
                sy = p[1] + int(math.sin(ang)*sr)
                c = lerp(oc, (200, 100, 255), random.uniform(0, 0.5))
                particles.append(Particle(sx, sy, c, "d",
                                          life=15, radius=2))

    if nh == 2:
        state = "Domain Expansion!"
        p2 = palm_ctr(hands_list[1], w, h)
        draw_aura(glow, p2[0], p2[1], 45, oc, t, rays=28)
        # connect with dark arcs
        p1 = palm_ctr(hands_list[0], w, h)
        draw_arc(glow, p1, p2, oc, cc, t*7, 3, 30)
        draw_arc(glow, p1, p2, cc, oc, t*7+1.5, 2, 30)

    return state


# ── 5. ONE PIECE (HAKI) ────────────────────────────────────────────────
def render_haki(glow, hands_list, w, h, t, cc, oc, particles, fc):
    nh = len(hands_list)
    state = "Idle"

    if nh >= 1:
        p = palm_ctr(hands_list[0], w, h)
        state = "Haki!"

        # Black lightning bolts from palm
        num_bolts = 5
        for b in range(num_bolts):
            ang = random.uniform(0, 2*math.pi)
            length = random.randint(40, 90)
            segs = 8
            prev_pt = p
            for s in range(1, segs+1):
                frac = s / segs
                bx = p[0] + math.cos(ang) * length * frac
                by = p[1] + math.sin(ang) * length * frac
                # jagged offset
                jx = random.randint(-8, 8)
                jy = random.randint(-8, 8)
                nx, ny = int(bx + jx), int(by + jy)
                # black-purple-white gradient
                col = lerp(oc, cc, frac)
                cv2.line(glow, prev_pt, (nx, ny), col, 2, cv2.LINE_AA)
                prev_pt = (nx, ny)

        # Haki coating (dark sphere overlay)
        cv2.circle(glow, p, 22, (40, 40, 40), -1, cv2.LINE_AA)
        cv2.circle(glow, p, 22, oc, 2, cv2.LINE_AA)

        # Electric sparks
        if fc % 2 == 0:
            for _ in range(4):
                ang = random.uniform(0, 2*math.pi)
                sr = random.randint(15, 40)
                sx = p[0] + int(math.cos(ang)*sr)
                sy = p[1] + int(math.sin(ang)*sr)
                c = lerp((255,255,255), oc, random.uniform(0, 0.6))
                particles.append(Particle(sx, sy, c, "d",
                                          life=10, radius=2))

        # Periodic flash
        if int(t * 4) % 3 == 0:
            cv2.circle(glow, p, 35, (100, 100, 100), -1, cv2.LINE_AA)

    if nh == 2:
        state = "Conqueror's Haki!"
        p2 = palm_ctr(hands_list[1], w, h)
        # Lightning between hands
        segs = 12
        prev_pt = palm_ctr(hands_list[0], w, h)
        dx = p2[0] - prev_pt[0]
        dy = p2[1] - prev_pt[1]
        for s in range(1, segs+1):
            frac = s / segs
            bx = prev_pt[0] + dx * frac / (segs / s) if s < segs else p2[0]
            by = prev_pt[1] + dy * frac / (segs / s) if s < segs else p2[1]
            bx = int(prev_pt[0] + dx * (s/segs) + random.randint(-10, 10))
            by = int(prev_pt[1] + dy * (s/segs) + random.randint(-10, 10))
            col = lerp(oc, cc, frac)
            cv2.line(glow, prev_pt, (bx, by), col, 3, cv2.LINE_AA)
            prev_pt = (bx, by)

        # Haki coating on second hand
        cv2.circle(glow, p2, 22, (40, 40, 40), -1, cv2.LINE_AA)
        cv2.circle(glow, p2, 22, oc, 2, cv2.LINE_AA)

    return state


# ── 6. ATTACK ON TITAN ─────────────────────────────────────────────────
def render_aot(glow, hands_list, w, h, t, cc, oc, particles,
               shockwaves, fc, prev_centers):
    nh = len(hands_list)
    state = "Idle"
    flash = 0
    shake = 0

    if nh >= 1:
        p = palm_ctr(hands_list[0], w, h)
        state = "Titan Shift"

        # Steam rising from hand
        if fc % 3 == 0:
            steam_burst(particles, p[0], p[1], oc, 4)

        # Aura glow
        draw_aura(glow, p[0], p[1], 30, oc, t, rays=16)

        # Detect sudden movement → shockwave
        fwd = False
        if prev_centers[0] is not None:
            mv = dist(p, prev_centers[0])
            if mv > 30:
                fwd = True
        prev_centers[0] = p

        if fwd:
            state = "TITAN TRANSFORM!"
            shockwaves.append(ShockwaveRing(p[0], p[1], oc, speed=14))
            steam_burst(particles, p[0], p[1], oc, 25)
            explode(particles, p[0], p[1], (100, 160, 255), 40)
            flash = 0.6
            shake = 10

    if nh == 2:
        p2 = palm_ctr(hands_list[1], w, h)
        state = "Rumbling!"
        # Double shockwave check
        if prev_centers[0] is not None:
            mv2 = dist(p2, prev_centers[0])
            if mv2 > 30:
                shockwaves.append(ShockwaveRing(p2[0], p2[1], oc, speed=16))
                steam_burst(particles, p2[0], p2[1], oc, 20)
                flash = 0.7
                shake = 14

        draw_aura(glow, p2[0], p2[1], 28, oc, t, rays=14)
        if fc % 3 == 0:
            steam_burst(particles, p2[0], p2[1], oc, 3)

    if nh == 0:
        prev_centers[0] = None

    return state, flash, shake


# ═══════════════════════════════════════════════════════════════════════════
#  HUD
# ═══════════════════════════════════════════════════════════════════════════

def draw_hud(f, fps, mode_id, state, pal_name, charge, h, w):
    # FPS
    cv2.putText(f, f"FPS: {fps:.0f}", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 200), 2, cv2.LINE_AA)
    # Mode
    mode = MODE_NAMES[mode_id]
    cv2.putText(f, mode, (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
    # State
    cv2.putText(f, state, (w - 300, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2, cv2.LINE_AA)
    # Palette
    cv2.putText(f, pal_name, (w - 300, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
    # Controls
    cv2.putText(f, "1-6: mode | c: colour | r: reset | q: quit",
                (15, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (140, 140, 140), 1, cv2.LINE_AA)
    # Charge bar (DBZ only)
    if mode_id == 1 and charge > 0:
        bw = 260
        bh = 14
        x0 = (w - bw) // 2
        y0 = 80
        fill = int(bw * min(charge / 100, 1.0))
        cv2.rectangle(f, (x0, y0), (x0+bw, y0+bh), (40,40,40), -1)
        if fill > 0:
            for i in range(fill):
                t = i / bw
                col = lerp((255, 180, 0), (0, 255, 255), t)
                cv2.line(f, (x0+i, y0), (x0+i, y0+bh), col, 1)
        cv2.rectangle(f, (x0, y0), (x0+bw, y0+bh), (200,200,200), 1)
        cv2.putText(f, "POWER", (x0-55, y0+12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200,200,200), 1, cv2.LINE_AA)


def screen_flash(frame, intensity):
    if intensity <= 0: return frame
    ov = np.full_like(frame, 255, dtype=np.uint8)
    return cv2.addWeighted(frame, 1.0, ov, min(intensity, 1.0)*0.55, 0)

def screen_shake(frame, amt):
    if amt <= 0: return frame
    sx = random.randint(-amt, amt)
    sy = random.randint(-amt, amt)
    M = np.float32([[1,0,sx],[0,1,sy]])
    return cv2.warpAffine(frame, M, (frame.shape[1], frame.shape[0]))


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    global GLOW

    # ── MediaPipe ───────────────────────────────────────────────────────
    try:
        _mp = mp.solutions.hands
        hands = _mp.Hands(static_image_mode=False, max_num_hands=MAX_HANDS,
                          min_detection_confidence=DET_CONF,
                          min_tracking_confidence=TRK_CONF)
        LEGACY = True
    except AttributeError:
        from mediapipe.tasks.python import vision as _v, BaseOptions as _B
        import urllib.request, os
        MP = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
        if not os.path.exists(MP):
            URL = ("https://storage.googleapis.com/mediapipe-models/"
                   "hand_landmarker/hand_landmarker/float16/latest/"
                   "hand_landmarker.task")
            print("[INFO] Downloading model …")
            urllib.request.urlretrieve(URL, MP)
        opts = _v.HandLandmarkerOptions(
            base_options=_B(model_asset_path=MP),
            running_mode=_v.RunningMode.IMAGE,
            num_hands=MAX_HANDS,
            min_hand_detection_confidence=DET_CONF,
            min_hand_presence_confidence=TRK_CONF)
        hands = _v.HandLandmarker.create_from_options(opts)
        LEGACY = False

    # ── Camera ──────────────────────────────────────────────────────────
    cap = None
    print(f"[INFO] Trying {DROIDCAM_URL}")
    tc = cv2.VideoCapture(DROIDCAM_URL)
    if tc.isOpened():
        ok, _ = tc.read()
        if ok: cap = tc; print("[INFO] DroidCam connected!")
        else: tc.release()
    if cap is None:
        for idx in range(5):
            tc = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if tc.isOpened():
                ok, _ = tc.read()
                if ok: cap = tc; print(f"[INFO] Camera index {idx}"); break
                tc.release()
    if cap is None:
        print("[ERROR] No camera!"); return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cap.set(cv2.CAP_PROP_FPS, 30)

    # ── State ───────────────────────────────────────────────────────────
    mode = 1
    sub_col = 0
    particles = []
    beams = []
    shockwaves = []
    state = "Idle"
    charge = [0.0]
    flash_i = 0.0
    shake_a = 0
    prev_d = [None]
    prev_c = [None]

    pt = time.time()
    fps = 0.0
    fc = 0

    print("[INFO] Ready. Press 1–6 to switch modes, q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret: continue
        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (W, H))
        fh, fw = H, W

        fc += 1
        now = time.time()
        if now - pt >= 0.5:
            fps = fc / (now - pt); fc = 0; pt = now
        t = time.time() % 1000

        # ── Detect ──────────────────────────────────────────────────────
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if LEGACY:
            r = hands.process(rgb)
            hl = r.multi_hand_landmarks or []
        else:
            mi = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            r = hands.detect(mi)
            hl = []
            for hh in r.hand_landmarks:
                class _L:
                    def __init__(s, l): s.x, s.y, s.z = l.x, l.y, l.z
                class _H:
                    def __init__(s, ls): s.landmark = [_L(l) for l in ls]
                hl.append(_H(hh))

        # ── Glow canvas ────────────────────────────────────────────────
        glow = np.zeros_like(frame, dtype=np.uint8)

        pal = PALETTES[mode]
        pal_name, cc, oc = pal[sub_col % len(pal)]

        # ── Render current mode ─────────────────────────────────────────
        f_add = 0.0
        s_add = 0

        if mode == 1:
            state, f_add, s_add = render_dbz(
                glow, hl, fw, fh, t, cc, oc, particles, beams,
                state, prev_d, prev_c, charge, fc)
        elif mode == 2:
            state = render_naruto(glow, hl, fw, fh, t, cc, oc, particles, fc)
        elif mode == 3:
            state = render_demon_slayer(
                glow, hl, fw, fh, t, cc, oc, particles, fc)
        elif mode == 4:
            state = render_jjk(
                glow, frame, hl, fw, fh, t, cc, oc, particles, fc)
        elif mode == 5:
            state = render_haki(glow, hl, fw, fh, t, cc, oc, particles, fc)
        elif mode == 6:
            state, f_add, s_add = render_aot(
                glow, hl, fw, fh, t, cc, oc, particles,
                shockwaves, fc, prev_c)

        flash_i = max(flash_i + f_add - 0.08, 0)
        shake_a = max(shake_a + s_add - 2, 0)

        # ── Beams ───────────────────────────────────────────────────────
        nb = []
        for b in beams:
            b.update()
            if b.alive():
                b.draw(glow)
                if fc % 2 == 0:
                    particles.append(Particle(
                        b.x+random.randint(-8,8), b.y+random.randint(-8,8),
                        b.oc, "exp", life=10, radius=3))
                nb.append(b)
        beams = nb

        # ── Shockwaves ──────────────────────────────────────────────────
        ns = []
        for sw in shockwaves:
            sw.update()
            if sw.alive():
                sw.draw(glow)
                ns.append(sw)
        shockwaves = ns

        # ── Particles ───────────────────────────────────────────────────
        np2 = []
        for p in particles:
            p.update()
            if p.alive():
                p.draw(glow)
                np2.append(p)
        particles = np2
        if len(particles) > 900:
            particles = particles[-900:]

        # ── Glow compositing ────────────────────────────────────────────
        b1 = cv2.GaussianBlur(glow, (25, 25), 0)
        comb = cv2.addWeighted(glow, 1.0, b1, GLOW, 0)
        b2 = cv2.GaussianBlur(comb, (45, 45), 0)
        gf = cv2.addWeighted(comb, 1.0, b2, 0.5 * GLOW, 0)
        output = cv2.addWeighted(frame, 1.0, gf, 1.0, 0)

        # ── Flash / shake ───────────────────────────────────────────────
        if flash_i > 0:
            output = screen_flash(output, flash_i)
        if shake_a > 0:
            output = screen_shake(output, int(shake_a))

        # ── HUD ─────────────────────────────────────────────────────────
        draw_hud(output, fps, mode, state, pal_name, charge[0], fh, fw)

        cv2.imshow(WINDOW_NAME, output)

        # ── Keys ────────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27): break
        elif key == ord('c'):
            sub_col = (sub_col + 1) % len(PALETTES[mode])
        elif key == ord('r'):
            particles.clear(); beams.clear(); shockwaves.clear()
            charge[0] = 0; flash_i = 0; shake_a = 0
        elif key in (ord('+'), ord('=')):
            GLOW = min(GLOW + 0.2, 3.0)
        elif key in (ord('-'), ord('_')):
            GLOW = max(GLOW - 0.2, 0.2)
        elif ord('1') <= key <= ord('6'):
            mode = key - ord('0')
            sub_col = 0
            particles.clear(); beams.clear(); shockwaves.clear()
            charge[0] = 0; state = "Idle"
            prev_d[0] = None; prev_c[0] = None

    cap.release()
    cv2.destroyAllWindows()
    if LEGACY: hands.close()
    print("[INFO] Closed.")


if __name__ == "__main__":
    main()
