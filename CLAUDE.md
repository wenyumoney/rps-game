# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

- **OS**: Windows 11
- **Shell**: bash (Git Bash)
- **Python**: Virtual env at `venv/` — always use `venv/Scripts/python`, not system python

## Project

Rock-Paper-Scissors game using webcam + MediaPipe Hand Landmarker (new Tasks API, not legacy `solutions`). The AI always wins or draws — it never lets the player win.

### Commands

| Task | Command |
|------|---------|
| Run game | `venv/Scripts/python rps_game.py` |
| Install deps | `venv/Scripts/pip install -r requirements.txt` |
| Syntax check | `venv/Scripts/python -c "import py_compile; py_compile.compile('rps_game.py', doraise=True)"` |

Or double-click `run.bat`.

### Architecture

Single-file (`rps_game.py`, ~600 lines) with these layers:

```
Camera (cv2) → Hand Detection (MediaPipe Tasks) → Gesture Classifier → Game SM → OpenCV Rendering
```

**Gesture classification** (`classify_gesture`): Uses 21 MediaPipe landmarks. A finger is "extended" when `tip.y < pip.y` (tip above PIP). Thumb uses `abs(tip.x - ip.x) > 0.05`. Classification: ≤1 extended → ROCK, ≥4 → PAPER, index+middle up and ring down → SCISSORS.

**Game state machine**: `COUNTDOWN` (3s, with ms resolution in last second) → `CAPTURE` (0.5s buffer, majority-vote from buffered gestures) → `RESULT` (2s VS display) → loop.

**AI logic**: `BEATS[user] = counter` — AI always picks the winning move against whatever the user showed. User draw is the best possible outcome.

**Rendering** (OpenCV on camera feed):
- Hand skeleton: 21 landmarks + 21 connection lines, drawn manually (no drawing_utils in Tasks API)
- Emoji icons: Rendered via PIL (`seguiemj.ttf`) with alpha blending for ✊🖐✌ gesture display
- VS screen: User gesture icon (left, green) vs AI gesture icon (right, orange) with divider + "beats" arrow
- Persistent snapshot: Composite freeze-frame (player side + AI emoji) captured at SHOOT moment, displayed top-left until next round

### Dependencies (in venv)

- `mediapipe==0.10.35` — Tasks API (`HandLandmarker` in IMAGE mode)
- `opencv-python` + `opencv-contrib-python` — camera + rendering
- `numpy>=2` — required by opencv-python 4.13+
- `pillow` — emoji rendering (pulled by matplotlib/mediapipe dependency)

### Model file

`hand_landmarker.task` (7.8MB) must be in the project root. Download URL:
```
https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

### Key constants

| Constant | Value | Purpose |
|----------|-------|---------|
| `COUNTDOWN_SECONDS` | 3.0 | 3→2→(1.0…0.1ms)→0 |
| `CAPTURE_SECONDS` | 0.5 | Gesture reading window |
| `RESULT_SECONDS` | 2.0 | VS display duration |
| `CAM_W × CAM_H` | 640×480 | Camera resolution |
| `min_hand_detection_confidence` | 0.7 | MediaPipe threshold |

### Dependency notes

- Must use **venv** — system python has numpy 1.x / tensorflow conflicts
- `mediapipe>=0.10.30` removed `solutions` API; this project uses the new `vision.HandLandmarker` Tasks API
- Google model download is slow in China; the file is checked into project to avoid re-downloading
