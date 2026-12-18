import cv2
import mediapipe as mp
import time
import math
import random

SWAP_HANDS = True
GAP = 14            # pixels between flowers (small = garland, no gaps)
PEN_GRACE = 0.3      # seconds the pen can vanish before the stroke ends
SMOOTH = 0.4         # how fast the pen follows your finger

COLORS = [(90, 80, 240), (193, 182, 255), (240, 170, 200), (140, 180, 255), (190, 230, 150)]
COLOR_NAMES = ["Coral", "Pink", "Lavender", "Peach", "Mint"]


def make_flower(x, y, color):
    size = random.randint(5, 7)             # random size, overlaps neighbours
    rot = random.randint(0, 72)             # random rotation
    leaf = random.random() < 0.33           # about 1 in 3 gets a leaf
    return (x, y, color, size, rot, leaf)


def draw_flower(img, x, y, color, size, rot, leaf):
    if leaf:
        cv2.ellipse(img, (x + size, y + size), (size, size // 2), 45, 0, 360, (90, 170, 80), -1)
    for k in range(5):
        angle = math.radians(k * 72 + rot)
        px = int(x + size * math.cos(angle))
        py = int(y + size * math.sin(angle))
        cv2.circle(img, (px, py), int(size * 0.75), color, -1, cv2.LINE_AA)
    cv2.circle(img, (x, y), size // 2, (120, 220, 255), -1, cv2.LINE_AA)


def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def fingers_up(hand):
    up = []
    up.append(dist(hand[4], hand[17]) > dist(hand[3], hand[17]))          # thumb
    for tip, joint in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        up.append(dist(hand[tip], hand[0]) > dist(hand[joint], hand[0]) * 1.15)
    return up


# Hand detector setup
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=RunningMode.VIDEO,
    num_hands=2
)
detector = HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
start = time.time()

points = []          # each flower: (x, y, color, size, rot, leaf)
color_index = 0
last_action = 0
fist_start = None
last_pt = None
pen_lost_time = None  # when the pen gesture was last lost
smooth_x = None
smooth_y = None
show_dots = True

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp = int((time.time() - start) * 1000)
    result = detector.detect_for_video(mp_image, timestamp)

    # 1. Sort hands into Left / Right
    hands = {}
    for i, hand in enumerate(result.hand_landmarks):
        label = result.handedness[i][0].category_name
        if SWAP_HANDS:
            if label == "Left":
                label = "Right"
            else:
                label = "Left"
        hands[label] = hand

        if show_dots:
            for point in hand:
                cv2.circle(frame, (int(point.x * w), int(point.y * h)), 3, (255, 0, 255), -1)
            cv2.putText(frame, label, (int(hand[0].x * w), int(hand[0].y * h) + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # 2. Lock: left palm open = unlocked
    unlocked = False
    if "Left" in hands:
        if sum(fingers_up(hands["Left"])) >= 4:
            unlocked = True

    pen_now = False

    # 3. Right hand actions
    if unlocked and "Right" in hands:
        right = hands["Right"]
        fingers = fingers_up(right)
        tip_x = int(right[8].x * w)
        tip_y = int(right[8].y * h)
        now = time.time()

        # Smoothing
        if smooth_x is None:
            smooth_x, smooth_y = tip_x, tip_y
        else:
            smooth_x = int(smooth_x + (tip_x - smooth_x) * SMOOTH)
            smooth_y = int(smooth_y + (tip_y - smooth_y) * SMOOTH)

        ok_sign = dist(right[4], right[8]) < 0.05 and fingers[2]
        fist = not any(fingers[1:])
        pen = fingers[1] and not fingers[2] and not fingers[3] and not fingers[4]

        if not fist:
            fist_start = None

        if ok_sign:
            if now - last_action > 1:
                color_index = (color_index + 1) % len(COLORS)
                last_action = now
        elif fist:
            if fist_start is None:
                fist_start = now
            elif now - fist_start > 0.7 and now - last_action > 1:
                points.clear()
                last_action = now
                fist_start = None
        elif pen:
            pen_now = True
            color = COLORS[color_index]
            if last_pt is None:
                points.append(make_flower(smooth_x, smooth_y, color))
                last_pt = (smooth_x, smooth_y)
            else:
                lx, ly = last_pt
                d = math.hypot(smooth_x - lx, smooth_y - ly)
                if d > GAP:
                    steps = int(d // GAP)
                    for s in range(1, steps + 1):
                        nx = int(lx + (smooth_x - lx) * s * GAP / d)
                        ny = int(ly + (smooth_y - ly) * s * GAP / d)
                        points.append(make_flower(nx, ny, color))
                    last_pt = (points[-1][0], points[-1][1])

        cv2.circle(frame, (smooth_x, smooth_y), 10, COLORS[color_index], 2, cv2.LINE_AA)
    else:
        smooth_x = None
        smooth_y = None

    # End the stroke only if the pen has been gone longer than the grace period
    if pen_now:
        pen_lost_time = None
    elif pen_lost_time is None:
        pen_lost_time = time.time()
    elif time.time() - pen_lost_time > PEN_GRACE:
        last_pt = None

    # 4. Draw all flowers
    for f in points:
        draw_flower(frame, *f)

    # 5. Dark see-through top bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 55), (30, 30, 30), -1)
    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

    if unlocked:
        cv2.putText(frame, "UNLOCKED", (15, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (150, 230, 150), 2, cv2.LINE_AA)
    else:
        cv2.putText(frame, "LOCKED", (15, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120, 120, 255), 2, cv2.LINE_AA)
    cv2.circle(frame, (190, 28), 10, COLORS[color_index], -1, cv2.LINE_AA);
    cv2.putText(frame, COLOR_NAMES[color_index], (208, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "ok=colour  fist=clear  h=dots  s=save", (15, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

    cv2.imshow("Air Canvas", frame)

    # 6. Keys
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('c'):
        points.clear()
    if key == ord('h'):
        show_dots = not show_dots
    if key == ord('s'):
        name = "air_art_" + str(int(time.time())) + ".png"
        cv2.imwrite(name, frame)
        print("Saved", name)

cap.release()
cv2.destroyAllWindows()