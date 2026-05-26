# Fake Product Detection Using Logo Recognition

Real-time counterfeit product detection via computer vision — detects brand logos,
compares them against authentic references, and flags fakes with a confidence score.

---

## Project Structure

```
fake_product_detector/
├── setup_project.py          ← Run this first!
├── demo.py                   ← Quick demo (no webcam/training needed)
├── analyze_image.py          ← Analyse photos / folders of images
├── webcam_detect.py          ← Live webcam / video detection
├── train_logo_model.py       ← Fine-tune YOLOv8 on your logo dataset
├── prepare_dataset.py        ← Dataset validation & splitting helpers
├── detector.py               ← Core detection engine
├── requirements.txt
├── utils/
│   ├── logo_comparator.py    ← ORB + SSIM + histogram comparison
│   ├── logo_database.py      ← Reference logo loader
│   └── visualizer.py         ← Bounding-box / overlay drawing
├── reference_logos/          ← Add authentic logos here!
│   ├── nike/
│   ├── adidas/
│   └── apple/
├── results/                  ← Annotated output images saved here
└── models/                   ← Put custom .pt weights here
```

---

## Quick Start

### 1 – Install

```bash
# Python 3.10+ required
python setup_project.py
```

This installs all dependencies and downloads YOLOv8n weights automatically.

### 2 – Add reference logos

Drop authentic logo images (`.jpg`, `.png`) into the brand folders:

```
reference_logos/nike/    logo1.jpg  logo2.png …
reference_logos/adidas/  logo1.jpg  …
reference_logos/apple/   logo1.jpg  …
```

More references = better accuracy. Aim for 3–10 per brand.

### 3 – Run the demo

```bash
python demo.py
```

Generates synthetic test images, runs the full pipeline, and saves results to `results/`.

---

## Usage

### Analyse a single image

```bash
python analyze_image.py --image path/to/product.jpg
python analyze_image.py --image product.jpg --save results/annotated.jpg
```

### Analyse a folder

```bash
python analyze_image.py --folder product_photos/ --save-dir results/
```

### Live webcam detection

```bash
python webcam_detect.py                      # default webcam
python webcam_detect.py --source 1           # second webcam
python webcam_detect.py --source video.mp4   # video file
```

**Webcam controls:**  `Q` / `ESC` quit  |  `S` screenshot  |  `P` pause  |  `R` reset FPS

### Export results to JSON

```bash
python analyze_image.py --image product.jpg --json results/output.json
```

---

## Training a Custom Logo Model (Optional but Recommended)

Using a general YOLOv8 model works for common objects, but a custom model trained
specifically on logo images will be far more accurate.

### 1 – Prepare dataset

Collect logo images and annotate them with [LabelImg](https://github.com/HumanSignal/labelImg)
or [Roboflow](https://roboflow.com) in YOLO format, then:

```bash
# Split into train/val
python prepare_dataset.py --split --src flat_data/ --out dataset/ --val-ratio 0.2

# Generate data.yaml
python prepare_dataset.py --gen-yaml --data dataset/ --classes nike adidas apple

# Validate structure
python prepare_dataset.py --check --data dataset/
```

### 2 – Train

```bash
python train_logo_model.py --data dataset/data.yaml --epochs 100 --batch 16
```

GPU training (recommended):

```bash
python train_logo_model.py --data dataset/data.yaml --epochs 100 --device 0
```

### 3 – Use your trained model

```bash
python analyze_image.py --image product.jpg --model runs/train/logo_detector/weights/best.pt
python webcam_detect.py --model runs/train/logo_detector/weights/best.pt
```

---

## How the Authenticity Score Works

Each detected logo is scored using three methods and combined with weights:

| Method | Weight | Description |
|--------|--------|-------------|
| ORB Feature Matching | 35 % | Keypoint descriptor matching |
| SSIM | 40 % | Structural similarity (shape/texture) |
| Colour Histogram | 25 % | Colour distribution comparison |

| Overall Score | Verdict |
|--------------|---------|
| ≥ 0.75 | ✅ Authentic (High confidence) |
| 0.55 – 0.74 | ✅ Authentic (Medium confidence) |
| 0.40 – 0.54 | ⚠️ Suspicious |
| < 0.40 | ❌ Likely Fake |

---

## Tips for Better Accuracy

1. **More reference images** – add varied lighting, angles, sizes.
2. **Train a custom YOLO model** on logo-specific data.
3. **Lower the threshold** (`--conf 0.25`) if logos are small or partially obscured.
4. **Good lighting** – ensure the product photo is well-lit and in focus.
5. **Expand to more brands** – just add a new sub-folder to `reference_logos/`.

---

## Requirements

- Python 3.10+
- PyTorch ≥ 2.0 (CPU or CUDA)
- See `requirements.txt` for full list

---

## License

MIT – free for personal and commercial use.
