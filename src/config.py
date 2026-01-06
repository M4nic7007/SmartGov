from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---------- CÂMARAS ----------
CAMERA_POSTURE = 0
CAMERA_FACE    = 2
CAMERA_HANDS   = 1

# ---------- RESOLUÇÃO ----------
FRAME_WIDTH  = 1280
FRAME_HEIGHT = 720

# ---------- FADIGA ----------
EAR_THRESHOLD = 0.21
WIN_PERCLOS  = 3.0
WIN_STATS    = 1.0

# ---------- MAOS ----------
TH_SPEED_REST = 15.0
