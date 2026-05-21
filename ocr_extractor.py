"""
ocr_extractor.py — PaddleOCR 2.7.3 + PaddlePaddle 2.6.2 + YOLOv8
"""

import os
os.environ['FLAGS_use_mkldnn'] = '0'

import cv2
import numpy as np
import re
from paddleocr import PaddleOCR
from ultralytics import YOLO
from dotenv import load_dotenv

load_dotenv()

# ── PaddleOCR 2.7.3 init ─────────────────────────────────────────────────
print("📦 Loading PaddleOCR 2.7.3 (DB-Net + SVTR)...")
OCR = PaddleOCR(
    use_angle_cls=True,
    lang=os.getenv("OCR_LANGUAGE", "en"),
    show_log=False,
    use_gpu=False,
)
print("✅ PaddleOCR ready.")

# ── YOLOv8 ───────────────────────────────────────────────────────────────
print("📦 Loading YOLOv8...")
YOLO_MODEL = YOLO("yolov8n.pt")
YOLO_CONF  = float(os.getenv("YOLO_CONFIDENCE", 0.25))
print("✅ YOLOv8 ready.")


# ═══════════════════════════════════════════════════════
# PREPROCESSING
# ═══════════════════════════════════════════════════════

def preprocess_for_ocr(image_np: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if h < 200 or w < 200:
        scale = max(200/h, 200/w)
        gray  = cv2.resize(gray, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray  = clahe.apply(gray)
    gray  = cv2.bilateralFilter(gray, 9, 75, 75)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def preprocess_plate(plate_np: np.ndarray) -> np.ndarray:
    h, w  = plate_np.shape[:2]
    up    = cv2.resize(plate_np, (w*3, h*3), interpolation=cv2.INTER_CUBIC)
    gray  = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    gray  = clahe.apply(gray)
    blur  = cv2.GaussianBlur(gray, (0, 0), 3)
    sharp = cv2.addWeighted(gray, 1.5, blur, -0.5, 0)
    return cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)


# ═══════════════════════════════════════════════════════
# YOLO
# ═══════════════════════════════════════════════════════

def detect_plate_region(image_np: np.ndarray) -> np.ndarray:
    results   = YOLO_MODEL(image_np, conf=YOLO_CONF, verbose=False)
    best_crop = None
    best_conf = 0.0
    keywords  = ["car","truck","bus","motorbike","license plate","vehicle","plate"]
    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            label  = YOLO_MODEL.names[cls_id].lower()
            if any(k in label for k in keywords) and conf > best_conf:
                best_conf = conf
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                pad = 10
                x1 = max(0, x1-pad); y1 = max(0, y1-pad)
                x2 = min(image_np.shape[1], x2+pad)
                y2 = min(image_np.shape[0], y2+pad)
                best_crop = image_np[y1:y2, x1:x2]
    if best_crop is not None and best_crop.size > 0:
        print(f"  🎯 YOLO: plate found (conf={best_conf:.2f})")
        return best_crop
    print("  ℹ️  YOLO: not found, using full image")
    return image_np


# ═══════════════════════════════════════════════════════
# PADDLEOCR 2.x — returns list of [bbox, (text, conf)]
# ═══════════════════════════════════════════════════════

def run_paddleocr(image_np: np.ndarray) -> tuple[str, list]:
    results = OCR.ocr(image_np, cls=True)
    if not results or results[0] is None:
        return "", []

    lines: list[str]  = []
    raw:   list[dict] = []

    for line in results[0]:
        try:
            _bbox, (text, conf) = line
            if str(text).strip():
                lines.append(str(text))
                raw.append({"text": str(text), "confidence": round(float(conf), 3)})
        except Exception:
            continue

    return " ".join(lines), raw


# ═══════════════════════════════════════════════════════
# POST PROCESSING
# ═══════════════════════════════════════════════════════

def extract_sim_number(t: str) -> str:
    # ICCID can end with letter suffix like U (common on Indian SIMs)
    c = re.sub(r"[\s\-]", "", t).upper()
    m = re.search(r"89\d{17,20}[A-Z]?", c)
    if m: return m.group()
    m = re.search(r"\d{14,21}[A-Z]?", c)
    if m: return m.group()
    return t.strip()

def extract_plate_number(t: str) -> str:
    c = re.sub(r"[\s\-\.]", "", t).upper()
    m = re.search(r"[A-Z]{2}\d{2}[A-Z]{1,3}\d{4}", c) or re.search(r"[A-Z0-9]{5,12}", c)
    return m.group() if m else t.strip().upper()

def extract_imei_number(t: str) -> str:
    c = re.sub(r"[\s\-\/]", "", t)
    m = re.search(r"\b\d{15}\b", c) or re.search(r"\d{14,16}", c)
    return m.group() if m else t.strip()


# ═══════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════

def extract_text(image_bytes: bytes, image_type: str) -> dict:
    np_arr   = np.frombuffer(image_bytes, np.uint8)
    image_np = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if image_np is None:
        return {"extracted_value": "", "raw_text": "decode error", "ocr_details": []}

    print(f"  🔍 {image_type} ({image_np.shape[1]}x{image_np.shape[0]})")

    if image_type == "NUMBER_PLATE":
        processed = preprocess_plate(detect_plate_region(image_np))
        raw_text, details = run_paddleocr(processed)
        extracted = extract_plate_number(raw_text)
    elif image_type == "SIM":
        raw_text, details = run_paddleocr(preprocess_for_ocr(image_np))
        extracted = extract_sim_number(raw_text)
    elif image_type == "IMEI":
        raw_text, details = run_paddleocr(preprocess_for_ocr(image_np))
        extracted = extract_imei_number(raw_text)
    else:
        raw_text, details = run_paddleocr(preprocess_for_ocr(image_np))
        extracted = raw_text.strip()

    print(f"  ✅ {image_type} → '{extracted}'")
    return {"extracted_value": extracted, "raw_text": raw_text, "ocr_details": details}