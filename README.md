# Air Canvas

Draw flowers in the air with your hands, using just a webcam.

![Demo](demo.gif)
<!-- Replace demo.gif with a recording of the app -->

## Features

- **Two-hand lock:** open your left palm to unlock drawing. Close it (or move it out of view) and drawing stops, so nothing gets drawn by accident.
- **Flower brush:** instead of a plain line, each stroke is a trail of small flowers. Colours: Coral, Pink, Lavender, Peach and Mint.
- **Right-hand gestures** (only work while unlocked):

  | Gesture | Action |
  |---|---|
  | Index finger up | Draw |
  | OK sign (thumb and index tips touching) | Change colour |
  | Fist (hold for about 1 second) | Clear the canvas |

- **Keyboard shortcuts:**

  | Key | Action |
  |---|---|
  | `h` | Show/hide the hand landmark dots |
  | `s` | Save the current frame as a PNG |
  | `c` | Clear the canvas |
  | `q` | Quit |

## How it works

1. **Webcam:** OpenCV reads frames from your webcam and flips them so it works like a mirror.
2. **Hand landmarks:** MediaPipe finds up to two hands and gives 21 landmark points (fingertips, knuckles, wrist) for each one.
3. **Gesture rules:** simple checks on those points decide which fingers are up, for example "only the index finger is up" means draw, and "thumb tip close to index tip" means OK sign.
4. **Flower drawing:** while drawing, flowers are placed along the path of your index fingertip. The position is smoothed a little so the line is less shaky.

## Tech stack

- Python
- OpenCV (`opencv-contrib-python`): webcam input and drawing
- MediaPipe Hand Landmarker: hand tracking (`hand_landmarker.task` model file)

## How to run

You need Python 3 and a webcam.

```bash
pip install -r requirements.txt
py air_canvas.py
```

Keep `hand_landmarker.task` in the same folder as `air_canvas.py`. On macOS or Linux, use `python3 air_canvas.py` instead of `py`.

## What I learned

- How MediaPipe represents a hand as 21 landmarks, and how to turn those points into gestures with simple rules.
- Working with live video in OpenCV: reading frames, mirroring, and drawing shapes on top.
- Small fixes make a big difference: smoothing the fingertip position, adding a short grace period so strokes don't break, and adding cooldowns so a gesture doesn't trigger many times in a row.
- Using a second hand as a "lock" is an easy way to avoid drawing by accident.
