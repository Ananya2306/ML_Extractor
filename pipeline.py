"""
pipeline.py
-----------
User ne manually 3 slots mein images daali:
  Slot 0 → SIM
  Slot 1 → NUMBER_PLATE  
  Slot 2 → IMEI

CLIP ab classify nahi karta — sirf confidence score deta hai
ki image us type se kitni match karti hai (for display only).
OCR extraction slot position se hoti hai.
"""

from typing import Optional
#from clip_classifier import get_confidence_for_type
from ocr_extractor import extract_text

# Slot order jo UI mein fix hai
SLOT_ORDER = ["SIM", "NUMBER_PLATE", "IMEI"]


def process_images(images: list[bytes]) -> dict:
    """
    images[0] = SIM image
    images[1] = NUMBER_PLATE image
    images[2] = IMEI image
    """
    results = {}

    for idx, img_bytes in enumerate(images):
        image_type = SLOT_ORDER[idx]
        print(f"\n── Slot {idx+1}: {image_type} ──────────────────────────")

        # CLIP se sirf confidence score lo (classify mat karo)
       # confidence = get_confidence_for_type(img_bytes, image_type)
        #print(f"  🤖 CLIP confidence for {image_type}: {confidence:.2%}")

        # OCR extraction (slot type pe based)
        ocr = extract_text(img_bytes, image_type)
        print(f"  ✅ Extracted: '{ocr['extracted_value']}'")

        results[image_type] = {
            #"confidence":      confidence,
            "extracted_value": ocr["extracted_value"],
            "raw_text":        ocr["raw_text"],
            "ocr_details":     ocr["ocr_details"],
        }

    return {
        "sim":               results["SIM"]["extracted_value"],
        "plate":             results["NUMBER_PLATE"]["extracted_value"],
        "imei":              results["IMEI"]["extracted_value"],
        "sim_raw":           results["SIM"]["raw_text"],
        "plate_raw":         results["NUMBER_PLATE"]["raw_text"],
        "imei_raw":          results["IMEI"]["raw_text"],
        #"sim_confidence":    results["SIM"]["confidence"],
        #"plate_confidence":  results["NUMBER_PLATE"]["confidence"],
        #"imei_confidence":   results["IMEI"]["confidence"],
        "unmatched":         [],
    }