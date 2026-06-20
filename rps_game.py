"""
Rock-Paper-Scissors vs AI
━━━━━━━━━━━━━━━━━━━━━━━
Uses your webcam + MediaPipe Hands to detect your gesture.
The AI ALWAYS wins (or draws) — it never lets you win.

Controls:
  Q — Quit
  R — Reset score

Requires: hand_landmarker.task model file in the same directory.
"""

import cv2
import numpy as np
import time
import os
from enum import Enum
from collections import Counter

from PIL import Image as PILImage, ImageDraw as PILDraw, ImageFont

from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe import Image, ImageFormat


# ═══════════════════════════════════════════════════════════════════
# Enums
# ═══════════════════════════════════════════════════════════════════

class Gesture(Enum):
    ROCK = 0
    PAPER = 1
    SCISSORS = 2
    UNKNOWN = 3


class GameState(Enum):
    COUNTDOWN = "countdown"
    CAPTURE = "capture"
    RESULT = "result"


# ═══════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════

COUNTDOWN_SECONDS = 3.0   # "3... 2... 1..."
CAPTURE_SECONDS = 0.5     # gesture reading window after "Shoot!"
RESULT_SECONDS = 2.0      # show result before next round

GESTURE_NAMES = {
    Gesture.ROCK: "Rock",
    Gesture.PAPER: "Paper",
    Gesture.SCISSORS: "Scissors",
    Gesture.UNKNOWN: "?",
}

GESTURE_EMOJI = {
    Gesture.ROCK: "\U0001F91B",     # ✊ (raised fist)
    Gesture.PAPER: "\U0001F590",    # 🖐 (hand with fingers splayed)
    Gesture.SCISSORS: "\U0000270C", # ✌ (victory hand)
}

# Cache for rendered emoji images
_emoji_cache = {}

# Try to find Windows emoji font
_EMOJI_FONT = None
_font_candidates = [
    r"C:\Windows\Fonts\seguiemj.ttf",
    r"C:\Windows\Fonts\seguisym.ttf",
]
for _fp in _font_candidates:
    if os.path.exists(_fp):
        try:
            _EMOJI_FONT = ImageFont.truetype(_fp, 120)
            break
        except Exception:
            pass

# What beats what: BEATS[user] = the move that defeats user
BEATS = {
    Gesture.ROCK: Gesture.PAPER,
    Gesture.PAPER: Gesture.SCISSORS,
    Gesture.SCISSORS: Gesture.ROCK,
}

# BGR Colors
C_GREEN = (0, 255, 0)
C_RED = (0, 0, 255)
C_BLUE = (255, 0, 0)
C_WHITE = (255, 255, 255)
C_BLACK = (0, 0, 0)
C_YELLOW = (0, 255, 255)
C_CYAN = (255, 255, 0)
C_ORANGE = (0, 165, 255)
C_PURPLE = (255, 0, 255)
C_GRAY = (128, 128, 128)

CAM_W = 640
CAM_H = 480

# ── MediaPipe Hand Connections (for skeleton drawing) ──────────
HAND_PAIRS = [
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index
    (0, 9), (9, 10), (10, 11), (11, 12),       # middle
    (0, 13), (13, 14), (14, 15), (15, 16),     # ring
    (0, 17), (17, 18), (18, 19), (19, 20),     # pinky
    (5, 9), (9, 13), (13, 17),                 # palm
]


# ═══════════════════════════════════════════════════════════════════
# Gesture Classification
# ═══════════════════════════════════════════════════════════════════

def classify_gesture(landmarks) -> Gesture:
    """
    Classify 21 hand landmarks (list of NormalizedLandmark) into a gesture.

    Landmarks:
      0: wrist
      1-4:  thumb (CMC, MCP, IP, tip)
      5-8:  index (MCP, PIP, DIP, tip)
      9-12: middle (MCP, PIP, DIP, tip)
      13-16: ring (MCP, PIP, DIP, tip)
      17-20: pinky (MCP, PIP, DIP, tip)

    A finger is "extended" when its tip is above its PIP joint (smaller y).
    Thumb uses horizontal distance from IP joint.
    """
    # Non-thumb fingers: extended if tip.y < pip.y (tip is higher)
    index_up = landmarks[8].y < landmarks[6].y
    middle_up = landmarks[12].y < landmarks[10].y
    ring_up = landmarks[16].y < landmarks[14].y
    pinky_up = landmarks[20].y < landmarks[18].y

    # Thumb: extended if tip.x is significantly different from IP joint x
    thumb_up = abs(landmarks[4].x - landmarks[3].x) > 0.05

    extended_count = sum([thumb_up, index_up, middle_up, ring_up, pinky_up])

    if extended_count <= 1:
        return Gesture.ROCK
    elif extended_count >= 4:
        return Gesture.PAPER
    elif index_up and middle_up and not ring_up:
        return Gesture.SCISSORS
    else:
        return Gesture.UNKNOWN


def get_counter(user_gesture: Gesture) -> Gesture:
    """Return the gesture that defeats `user_gesture`."""
    return BEATS.get(user_gesture, Gesture.ROCK)


def judge(user: Gesture, ai: Gesture) -> str:
    """Return 'ai', 'draw', or 'user'."""
    if user == ai:
        return "draw"
    elif BEATS.get(user) == ai:
        return "ai"
    else:
        return "user"


# ═══════════════════════════════════════════════════════════════════
# Drawing Utilities
# ═══════════════════════════════════════════════════════════════════

def put_text(img, text, x, y, scale=1.0, color=C_WHITE, thick=2, center=True):
    """Draw text with a black shadow. If center=True, (x,y) is text center."""
    if center:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
        x -= tw // 2
        y += th // 2
    cv2.putText(img, text, (x + 2, y + 2), cv2.FONT_HERSHEY_DUPLEX,
                scale, C_BLACK, thick + 1, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_DUPLEX,
                scale, color, thick, cv2.LINE_AA)


def put_big(img, text, center_y, color=C_WHITE, scale=3.5):
    """Large centered text for countdown / results."""
    put_text(img, text, img.shape[1] // 2, center_y, scale, color, 5)


def _render_emoji(emoji_char: str, size: int) -> np.ndarray:
    """Render an emoji character as an OpenCV BGRA image using PIL."""
    cache_key = (emoji_char, size)
    if cache_key in _emoji_cache:
        return _emoji_cache[cache_key].copy()

    pil_img = PILImage.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = PILDraw.Draw(pil_img)

    if _EMOJI_FONT:
        font = _EMOJI_FONT.font_variant(size=size)
        draw.text((size // 2, size // 2), emoji_char, font=font, anchor="mm", embedded_color=True)
    else:
        # Fallback: render as large text
        fallback_font = ImageFont.truetype("arial.ttf", int(size * 0.85))
        # Map emojis to ASCII fallbacks
        fallback_map = {"\U0001F91B": "O", "\U0001F590": "III", "\U0000270C": "V"}
        draw.text((size // 2, size // 2), fallback_map.get(emoji_char, "?"),
                  font=fallback_font, anchor="mm", fill=(255, 255, 255, 255))

    rgba = np.array(pil_img)
    _emoji_cache[cache_key] = rgba.copy()
    return rgba


def draw_gesture_icon(img, gesture: Gesture, cx, cy, size=80, color=C_WHITE):
    """Draw an intuitive gesture icon (emoji) centered at (cx, cy)."""
    emoji_char = GESTURE_EMOJI.get(gesture, "?")

    # Render emoji
    emoji_size = int(size * 2.2)
    emoji_rgba = _render_emoji(emoji_char, emoji_size)

    # Place onto frame
    x1 = cx - emoji_size // 2
    y1 = cy - emoji_size // 2
    x2 = x1 + emoji_size
    y2 = y1 + emoji_size

    # Clamp to frame bounds
    h, w = img.shape[:2]
    ox1, oy1 = max(0, x1), max(0, y1)
    ox2, oy2 = min(w, x2), min(h, y2)
    ex1, ey1 = ox1 - x1, oy1 - y1
    ex2, ey2 = emoji_size - (x2 - ox2), emoji_size - (y2 - oy2)

    if ox2 <= ox1 or oy2 <= oy1:
        return

    roi = img[oy1:oy2, ox1:ox2]
    emoji_slice = emoji_rgba[ey1:ey2, ex1:ex2]

    # Alpha blend
    alpha = emoji_slice[:, :, 3:4] / 255.0
    img_bgr = emoji_slice[:, :, :3]  # BGR order from PIL RGBA

    blended = (alpha * img_bgr + (1 - alpha) * roi).astype(np.uint8)
    img[oy1:oy2, ox1:ox2] = blended

    # Draw a subtle glow ring around the icon area
    ring_r = emoji_size // 2 + 6
    cv2.circle(img, (cx, cy), ring_r, color, 2, cv2.LINE_AA)


def overlay_rect(img, x1, y1, x2, y2, color, alpha=0.5):
    """Semi-transparent filled rectangle."""
    roi = img[y1:y2, x1:x2]
    if roi.size == 0:
        return
    fill = np.full(roi.shape, color, dtype=np.uint8)
    cv2.addWeighted(fill, alpha, roi, 1 - alpha, 0, roi)


def draw_hand_skeleton(frame, landmarks, color=C_GREEN, circle_r=4):
    """Draw hand landmarks and connections on the frame."""
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    # Draw connections
    for a, b in HAND_PAIRS:
        cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)

    # Draw landmarks
    for i, (px, py) in enumerate(pts):
        # Wrist and fingertips are larger
        r = circle_r + 2 if i in (0, 4, 8, 12, 16, 20) else circle_r
        cv2.circle(frame, (px, py), r, C_WHITE, -1, cv2.LINE_AA)
        cv2.circle(frame, (px, py), r, color, 2, cv2.LINE_AA)


# ═══════════════════════════════════════════════════════════════════
# Main Game
# ═══════════════════════════════════════════════════════════════════

def main():
    print("=" * 55)
    print("   Rock-Paper-Scissors vs AI")
    print("   AI NEVER lets you win. Try your luck!")
    print("   [Q]uit  [R]eset score")
    print("=" * 55)

    # ── Init MediaPipe Hand Landmarker ───────────────────────────
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "hand_landmarker.task")

    if not os.path.exists(model_path):
        print(f"\nERROR: Model file not found at:\n  {model_path}")
        print("Download it from:")
        print("  https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker")
        return

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_tracking_confidence=0.5,
    )
    detector = vision.HandLandmarker.create_from_options(options)

    # ── Camera ──────────────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)

    if not cap.isOpened():
        print("ERROR: Cannot open webcam!")
        detector.close()
        return

    # ── Game state ──────────────────────────────────────────────
    state = GameState.COUNTDOWN
    state_start = time.time()
    capture_buffer = []
    user_move = Gesture.UNKNOWN
    ai_move = Gesture.UNKNOWN
    user_score = 0
    ai_score = 0
    draws = 0
    result_text = ""
    live_gesture = Gesture.UNKNOWN
    hand_seen = False
    snapshot = None      # frozen frame of player's hand at capture moment
    snapshot_time = 0.0  # when the snapshot was taken

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        # Mirror for natural self-view
        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # ── Hand Detection ──────────────────────────────────────
        mp_image = Image(image_format=ImageFormat.SRGB, data=frame_rgb)
        result = detector.detect(mp_image)
        hand_seen = False

        if result.hand_landmarks:
            for landmarks in result.hand_landmarks:
                draw_hand_skeleton(frame, landmarks, C_GREEN)
                live_gesture = classify_gesture(landmarks)
                hand_seen = True

        # ── State Machine ───────────────────────────────────────
        now = time.time()
        elapsed = now - state_start

        if state == GameState.COUNTDOWN:
            remaining = COUNTDOWN_SECONDS - elapsed

            if remaining > 0:
                if remaining > 1.0:
                    # Integer countdown: 3, 2
                    count = int(np.ceil(remaining))
                    put_big(frame, str(count), frame.shape[0] // 2 - 50, C_CYAN, 4.5)
                else:
                    # Millisecond countdown: 1.0, 0.9, 0.8...
                    ms_text = f"{remaining:.1f}"
                    # Color shifts from cyan to yellow as countdown nears zero
                    mix = 1.0 - remaining  # 0→1
                    r = int(255 * mix)
                    g = int(255 * (1 - mix))
                    b = int(255 * (1 - mix * 0.5))
                    ms_color = (b, g, r)  # BGR: cyan→orange→red
                    put_big(frame, ms_text, frame.shape[0] // 2 - 50, ms_color, 4.5)
                put_text(frame, "Show your hand!", frame.shape[1] // 2,
                         frame.shape[0] // 2 + 30, 1.0, C_WHITE, 2)
                if not hand_seen:
                    put_text(frame, "No hand detected", frame.shape[1] // 2,
                             frame.shape[0] // 2 + 70, 0.7, C_YELLOW, 2)
            else:
                state = GameState.CAPTURE
                state_start = now
                capture_buffer.clear()

        elif state == GameState.CAPTURE:
            put_big(frame, "SHOOT!", frame.shape[0] // 2 - 50, C_YELLOW, 4.0)
            # Progress bar for capture window
            bar_w = int(300 * min(elapsed / CAPTURE_SECONDS, 1.0))
            bar_x = (frame.shape[1] - 300) // 2
            bar_y = frame.shape[0] // 2 + 50
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + 300, bar_y + 8), C_WHITE, 1)
            cv2.rectangle(frame, (bar_x + 2, bar_y + 2),
                          (bar_x + bar_w - 2, bar_y + 6), C_CYAN, -1)

            if elapsed < CAPTURE_SECONDS:
                capture_buffer.append(live_gesture if hand_seen else Gesture.UNKNOWN)
            else:
                # Determine user's final move
                if capture_buffer:
                    tallied = Counter(capture_buffer)
                    # Filter out UNKNOWN if we have valid gestures
                    valid = {g: c for g, c in tallied.items() if g != Gesture.UNKNOWN}
                    if valid:
                        user_move = max(valid, key=valid.get)
                    else:
                        user_move = tallied.most_common(1)[0][0]
                else:
                    user_move = Gesture.UNKNOWN

                # AI counters — ALWAYS wins or draws
                ai_move = get_counter(user_move)

                # ── Build composite snapshot: player hand + AI gesture ──
                snap_h, snap_w = frame.shape[:2]
                half_w = snap_w // 2
                player_side = frame[:, :half_w].copy()  # Left half = player

                # Right side = AI's gesture on dark bg
                ai_side = np.full((snap_h, half_w, 3), (20, 20, 30), dtype=np.uint8)
                ai_emoji = GESTURE_EMOJI.get(ai_move, "?")
                emoji_rgba = _render_emoji(ai_emoji, min(half_w, snap_h) // 2)
                es = emoji_rgba.shape[0]
                ex1 = (half_w - es) // 2
                ey1 = (snap_h - es) // 2
                roi = ai_side[ey1:ey1 + es, ex1:ex1 + es]
                alpha_e = emoji_rgba[:, :, 3:4] / 255.0
                roi[:] = (alpha_e * emoji_rgba[:, :, :3] + (1 - alpha_e) * roi).astype(np.uint8)

                # Label on AI side
                put_text(ai_side, "AI", half_w // 2, snap_h - 30, 1.0, C_ORANGE, 2)
                ai_label = GESTURE_NAMES[ai_move]
                put_text(ai_side, ai_label, half_w // 2, snap_h - 70, 0.7, C_WHITE, 1)

                # Label on player side
                put_text(player_side, "YOU", half_w // 2, snap_h - 30, 1.0, C_GREEN, 2)
                if user_move != Gesture.UNKNOWN:
                    put_text(player_side, GESTURE_NAMES[user_move],
                             half_w // 2, snap_h - 70, 0.7, C_WHITE, 1)

                # Divider between the two halves
                cv2.line(player_side, (half_w - 1, 0), (half_w - 1, snap_h), C_WHITE, 2, cv2.LINE_AA)

                # Combine: player left + AI right
                composite = np.hstack([player_side, ai_side])
                # "CAPTURED" banner at top
                overlay_rect(composite, 0, 0, snap_w, 28, (0, 0, 0), 0.5)
                put_text(composite, "CAPTURED", snap_w // 2, 15, 0.6, C_YELLOW, 1)

                snapshot = composite
                snapshot_time = now

                # Score
                verdict = judge(user_move, ai_move)
                if verdict == "ai":
                    ai_score += 1
                    result_text = "YOU LOSE!"
                elif verdict == "draw":
                    draws += 1
                    result_text = "DRAW!"
                else:
                    user_score += 1
                    result_text = "YOU WIN?!"

                state = GameState.RESULT
                state_start = now

        elif state == GameState.RESULT:
            lose = "LOSE" in result_text
            res_color = C_RED if lose else (C_YELLOW if "DRAW" in result_text else C_GREEN)

            # ── Result banner at top ─────────────────────────
            put_big(frame, result_text, 80, res_color, 3.0)

            # ── VS layout: YOU (left) vs AI (right) ──────────
            h, w = frame.shape[:2]
            mid_x = w // 2
            icon_y = h // 2 + 20

            # User side (left)
            user_cx = mid_x - 140
            user_label = GESTURE_NAMES[user_move]
            draw_gesture_icon(frame, user_move, user_cx, icon_y, 70, C_GREEN)
            put_text(frame, "YOU", user_cx, icon_y + 95, 0.9, C_GREEN, 2)
            put_text(frame, user_label, user_cx, icon_y + 125, 0.7, C_WHITE, 1)

            # AI side (right)
            ai_cx = mid_x + 140
            ai_label = GESTURE_NAMES[ai_move]
            draw_gesture_icon(frame, ai_move, ai_cx, icon_y, 70, C_ORANGE)
            put_text(frame, "AI", ai_cx, icon_y + 95, 0.9, C_ORANGE, 2)
            put_text(frame, ai_label, ai_cx, icon_y + 125, 0.7, C_WHITE, 1)

            # VS divider
            cv2.line(frame, (mid_x, icon_y - 85), (mid_x, icon_y + 85), C_WHITE, 2, cv2.LINE_AA)
            put_text(frame, "VS", mid_x, icon_y - 50, 1.5, C_CYAN, 3)

            # Vs. comparison arrows
            if not lose and "DRAW" not in result_text:
                pass  # User win shouldn't happen
            elif lose:
                # Arrow from AI to user (AI wins)
                arrow_x = mid_x + 20
                cv2.arrowedLine(frame, (arrow_x, icon_y - 10), (arrow_x - 60, icon_y - 10),
                                C_RED, 3, cv2.LINE_AA, tipLength=0.3)
                put_text(frame, "beats", mid_x - 20, icon_y - 30, 0.55, C_RED, 1)

            # Next round hint
            remain = RESULT_SECONDS - elapsed
            if remain < 0.8:
                put_text(frame, "Next round...", frame.shape[1] // 2,
                         icon_y + 145, 0.8, C_WHITE, 2)

            if elapsed >= RESULT_SECONDS:
                state = GameState.COUNTDOWN
                state_start = now
                user_move = Gesture.UNKNOWN
                ai_move = Gesture.UNKNOWN

        # ── Always-visible HUD ──────────────────────────────────
        # Top bar
        overlay_rect(frame, 0, 0, frame.shape[1], 52, (0, 0, 0), 0.55)
        score_line = f"YOU  {user_score}   |   AI  {ai_score}   |   DRAW  {draws}"
        put_text(frame, score_line, frame.shape[1] // 2, 20, 0.7, C_WHITE, 2)

        # Tagline
        put_text(frame, "AI NEVER lets you win",
                 frame.shape[1] // 2, 42, 0.45, C_PURPLE, 1)

        # Bottom-left: real-time gesture
        if hand_seen:
            g_label = GESTURE_NAMES[live_gesture]
            g_color = C_GREEN if live_gesture != Gesture.UNKNOWN else C_GRAY
            put_text(frame, g_label, 18, frame.shape[0] - 18,
                     0.65, g_color, 2, center=False)
        else:
            put_text(frame, "No hand", 18, frame.shape[0] - 18,
                     0.55, C_GRAY, 1, center=False)

        # Bottom-right: controls
        put_text(frame, "[Q]uit  [R]eset", frame.shape[1] - 18,
                 frame.shape[0] - 18, 0.5, C_WHITE, 1, center=False)

        # ── Persistent snapshot of player's last captured hand ──
        if snapshot is not None:
            snap_h, snap_w = snapshot.shape[:2]
            inset_w = 160
            inset_h = int(inset_w * snap_h / snap_w)
            inset = cv2.resize(snapshot, (inset_w, inset_h))

            # Place at top-left below the score bar
            ix, iy = 20, 68
            bx1, by1 = ix - 3, iy - 3
            bx2, by2 = ix + inset_w + 3, iy + inset_h + 3
            # Dark background
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (30, 30, 30), -1, cv2.LINE_AA)
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), C_GREEN, 2, cv2.LINE_AA)
            frame[iy:iy + inset_h, ix:ix + inset_w] = inset

            # "CAPTURED" label — flashes briefly when new
            age = now - snapshot_time
            if age < 0.6:
                label_color = C_YELLOW
                label_text = "NEW!"
            else:
                label_color = C_GREEN
                label_text = "LAST HAND"
            put_text(frame, label_text, ix + inset_w // 2, iy - 10,
                     0.45, label_color, 1)

        # ── Display ─────────────────────────────────────────────
        cv2.imshow("Rock-Paper-Scissors vs AI", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            user_score = ai_score = draws = 0
            state = GameState.COUNTDOWN
            state_start = time.time()
            snapshot = None
            print("  Score reset!")

    # ── Cleanup ─────────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()
    detector.close()

    print()
    print("=" * 55)
    print(f"  Final — YOU {user_score}  :  AI {ai_score}  :  {draws} Draws")
    if user_score == 0 and draws == 0:
        print("  Perfect game. AI didn't let you win once!")
    print("=" * 55)


if __name__ == "__main__":
    main()
