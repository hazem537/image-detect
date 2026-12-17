# Playing Card Live Detector

Desktop Python app that streams from a laptop or USB camera, finds multiple playing cards in real time, draws a box on each card, and shows the rank + suit.

## Detection modes

1. **YOLO (ready model)** — default Fast YOLOv8n. Switch to Accurate YOLOv8l when you need more precision.
2. **OpenCV templates** — classic contour + corner template matching (offline, no neural net).

Performance controls (right panel):
- **YOLO model**: Fast (small) or Accurate (large)
- **Lighting enhance**: on/off
- **Detect size**: 416 / 640 / 960
- **Detect every N frames**: 1 = every frame (heavy); 3–5 = smoother live video

Draw a **scan area** on the live camera or video (click-drag). The app only reads cards inside that box, which usually gives a cleaner result.

Each seat can use **Camera** or **Video** (mp4 / avi / mkv / mov). **Loop video** repeats the clip so detection keeps running.

## Device requirements

| Goal | CPU | RAM | GPU | Cameras |
|---|---|---|---|---|
| 1 cam, Fast, 640 | 4-core (i5 / Ryzen 5) | 8 GB | not needed | 1 USB or laptop |
| 4 cams, Fast, 640, skip 4 | 8-core (i7 / Ryzen 7) | 16 GB | optional | 4× USB 3 cameras, separate ports |
| **Best** 4 cams, Accurate, 960 | 8-core+ | **32 GB** | **NVIDIA 8 GB+** (RTX 3060 / 4060 or better), CUDA PyTorch | 4× 1080p USB 3, good light |

Best resolution is not only the model: use 1080p cameras, even table light, camera looking down, tight scan boxes. Without an NVIDIA GPU, keep **Fast + 640 + skip 4** for four seats.

OS: Windows 10/11 64-bit. Python 3.10–3.12 is the most reliable for GPU Torch (3.14 works on CPU).

## Setup

```bash
cd "d:\image detect"
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
python scripts/generate_templates.py
```

Or double-click `run.bat`.

## Run

```bash
python main.py
```

## Four players (P1–P4)

The window always has **P1 P2 P3 P4**. Each seat is a separate camera instance with its **own model** (Fast or Accurate). Duplicate card names in one seat are dropped (distinct only).

Live snapshot is written to `output/table.json` for later Firebase submit:

```json
{
  "p1": { "cards": ["AS", "KH"], "count": 2, "items": [...] },
  "p2": { "cards": ["10D"], "count": 1 },
  "p3": { "cards": [] },
  "p4": { "cards": [] }
}
```

Windows locks one webcam per view — use four different cameras. With 4 cams, keep Fast + skip 4+ unless you have a strong GPU.

### Hand log

Turn **Hand log** on (default). A card that stays in view is **drawn**; a card that leaves the scan box is **played**. Bottom line shows **remaining** hands.

Files:
- `output/hands.json` — remaining cards per player
- `output/hand_log.jsonl` — one event per line (`drawn` / `played`)

## What actually improves the read

| Factor | Why it matters |
|---|---|
| Light | Even table light beats a bigger model. Avoid glare on plastic. |
| Angle | Camera looking down ~30–60°. Side-on views warp the card. |
| Scan box | Draw tight around the cards. Less table noise, faster crop. |
| Separation | Overlapping cards confuse boxes. Leave a gap. |
| Model | Fast = speed. Accurate = better names, much heavier. |
| Detect skip | Every 3–5 frames keeps live video smooth. |
| Size | 640 is the sweet spot. 960 is slower. 416 is lightest. |
| One GPU/CPU | Two cameras ≈ two detects. Prefer Fast + skip when both run. |

## How to use

1. Each seat: source **Camera** or **Video**.
2. For video: **Open video**, then **Start** (tick Loop video to repeat).
3. For camera: pick the webcam and **Start**.
4. **Drag on the preview** to draw the scan box around the cards.
5. Tune speed: lighting Off, detect every 3 frames, size 640.
6. For max accuracy: Accurate model, lighting On, detect every 1 frame, size 960.

## Tips for better results

- Even lighting; avoid strong glare.
- Camera looking down at the table (~30–60°).
- Cards mostly separated (light overlap is usually OK for YOLO).
- First launch downloads ~6–7 MB model weights.
