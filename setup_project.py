#!/usr/bin/env python3
"""
setup_project.py
----------------
One-time setup script. Run this first after cloning/extracting the project.

  python setup_project.py

What it does
------------
  1. Checks Python version (≥ 3.10 required).
  2. Installs all pip dependencies.
  3. Creates the reference logo directory tree with README placeholders.
  4. Downloads YOLOv8n weights (small, ~6 MB) for immediate use.
  5. Prints a quick-start guide.
"""

import subprocess
import sys
from pathlib import Path


def check_python():
    v = sys.version_info
    if v < (3, 10):
        print(f"❌ Python 3.10+ required. You have {v.major}.{v.minor}")
        sys.exit(1)
    print(f"✅ Python {v.major}.{v.minor}.{v.micro}")


def install_deps():
    req = Path("requirements.txt")
    if not req.exists():
        print("❌ requirements.txt not found. Are you in the project directory?")
        sys.exit(1)
    print("📦 Installing dependencies (this may take a minute) …")
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        capture_output=False,
    )
    if result.returncode != 0:
        print("❌ pip install failed. Check the error above.")
        sys.exit(1)
    print("✅ Dependencies installed.")


def create_dirs():
    brands = ["nike", "adidas", "apple"]
    for brand in brands:
        d = Path("reference_logos") / brand
        d.mkdir(parents=True, exist_ok=True)
        readme = d / "README.txt"
        if not readme.exists():
            readme.write_text(
                f"Add authentic {brand.upper()} logo images here.\n"
                "Formats accepted: .jpg  .jpeg  .png  .bmp  .webp\n"
                "Tip: include several angles / sizes for better matching.\n"
            )
    Path("results").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    print("✅ Directory structure created.")


def download_weights():
    try:
        from ultralytics import YOLO
        print("📥 Downloading YOLOv8n weights …")
        YOLO("yolov8n.pt")   # triggers auto-download on first load
        print("✅ YOLOv8n weights ready.")
    except Exception as exc:
        print(f"⚠️  Could not pre-download weights: {exc}")
        print("   They will be downloaded automatically on first run.")


def print_guide():
    print("""
╔══════════════════════════════════════════════════════════════╗
║          Fake Product Detector – Quick-Start Guide           ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  1. Add authentic reference logos:                           ║
║       reference_logos/nike/    ← add .jpg / .png files      ║
║       reference_logos/adidas/                                ║
║       reference_logos/apple/                                 ║
║                                                              ║
║  2. Run the demo (no webcam needed):                         ║
║       python demo.py                                         ║
║                                                              ║
║  3. Analyse a product photo:                                 ║
║       python analyze_image.py --image product.jpg            ║
║       python analyze_image.py --folder photos/               ║
║                                                              ║
║  4. Live webcam detection:                                   ║
║       python webcam_detect.py                                ║
║       python webcam_detect.py --source 1   (second camera)  ║
║                                                              ║
║  5. Train a custom logo model (optional):                    ║
║       python prepare_dataset.py --download-refs              ║
║       python train_logo_model.py --data dataset/data.yaml    ║
║       python analyze_image.py --model runs/train/.../best.pt ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
""")


if __name__ == "__main__":
    print("\n=== Fake Product Detector – Setup ===\n")
    check_python()
    install_deps()
    create_dirs()
    download_weights()
    print_guide()
