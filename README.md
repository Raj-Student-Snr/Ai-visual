# AI Visual FX — Real-Time Glowing Energy Between Hands

A real-time computer-vision effect that tracks both hands via MediaPipe
and renders futuristic glowing energy arcs, gradient lines, and animated
particles between corresponding finger tips.

## Demo Setup

| Requirement | Details |
|---|---|
| Python | 3.9+ |
| Camera | Physical webcam **or** Android phone via DroidCam / Iriun Webcam |

## Quick Start

```bash
# 1 — Install dependencies
pip install -r requirements.txt

# 2 — (Optional) Start DroidCam / Iriun on your phone & connect

# 3 — Run
python ai_visual_fx.py
```

## Camera Index

If the wrong camera opens, change `CAMERA_INDEX` at the top of
`ai_visual_fx.py`:

```python
CAMERA_INDEX = 1   # try 0, 1, 2 …
```

## Controls

| Key | Action |
|---|---|
| `q` / `ESC` | Quit |
| `1`–`5` | Switch colour theme |
| `p` | Pause / resume |
| `+` / `-` | Increase / decrease glow intensity |

## Features

- **Two-hand mode** — glowing gradient lines + energy arcs between matching finger tips
- **One-hand mode** — pulsing aura around finger tips
- **Animated particles** — drift along the energy lines
- **5 colour themes** — pink→yellow, blue→green, orange→purple, green→red, white→cyan
- **FPS counter** on screen
- **Horizontal flip** for natural mirror interaction
