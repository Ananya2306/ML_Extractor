"""
clip_classifier.py
------------------
Ab CLIP classify nahi karta.
Sirf ek specific type ke liye confidence score return karta hai.

get_confidence_for_type(image_bytes, "SIM") 
  → kitna sure hai CLIP ki ye SIM image hai
"""

import clip
import torch
from PIL import Image
import io
from typing import cast

print("📦 Loading CLIP model (ViT-B/32)...")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL, PREPROCESS = clip.load("ViT-B/32", device=DEVICE)
MODEL.eval()
print(f"✅ CLIP loaded on {DEVICE}")

PROMPTS: dict[str, list[str]] = {
    "SIM": [
        "a red or white SIM card label with SIM NO and barcode",
        "a SIM card sticker showing SIM NO followed by long number",
        "a telecom SIM card with ICCID number starting with 89",
        "a mobile SIM card packet label with IMSI and SIM number",
        "a jio airtel vi bsnl SIM card with printed serial number",
        "a SIM card with QR code and long numeric serial number",
    ],
    "NUMBER_PLATE": [
        "an Indian yellow or white vehicle number plate on bumper",
        "a bus or truck number plate with state code like KA MH DL",
        "a vehicle registration plate with two letters two digits",
        "an orange yellow number plate on Indian vehicle bumper",
        "a rectangular number plate on front or rear of vehicle",
        "Indian vehicle license plate with alphanumeric registration",
    ],
    "IMEI": [
        "a white or blue barcode sticker on a cardboard box with IMEI number",
        "a device box label sticker showing IMEI colon followed by 15 digits",
        "a mobile phone box with IMEI printed below barcode",
        "a small rectangular sticker with IMEI 15 digit number on box",
        "a product label with barcode and IMEI serial number on packaging",
        "a shipping label or box sticker with IMEI number printed",
    ],
}

# Pre-compute all text embeddings once
TEXT_EMBEDDINGS: dict[str, torch.Tensor] = {}
with torch.no_grad():
    for label, prompts in PROMPTS.items():
        tokens = clip.tokenize(prompts).to(DEVICE)
        emb    = MODEL.encode_text(tokens)
        emb    = emb / emb.norm(dim=-1, keepdim=True)
        TEXT_EMBEDDINGS[label] = emb.mean(dim=0)

print("✅ CLIP text embeddings pre-computed.")

'''
def get_confidence_for_type(image_bytes: bytes, image_type: str) -> float:
    """
    Ek specific type ke liye CLIP confidence score return karo.
    Ye classify nahi karta — sirf ye batata hai ki image us type se kitni match karti hai.
    """
    image        = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image_tensor = cast(torch.Tensor, PREPROCESS(image))
    image_input  = image_tensor.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        img_emb = MODEL.encode_image(image_input)
        img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)

    labels     = list(TEXT_EMBEDDINGS.keys())
    text_stack = torch.stack([TEXT_EMBEDDINGS[l] for l in labels])
    sims       = (img_emb @ text_stack.T).squeeze(0)
    probs      = sims.softmax(dim=0).cpu().tolist()

    scores: dict[str, float] = {
        lbl: round(float(prob), 4) for lbl, prob in zip(labels, probs)
    }
    return scores.get(image_type, 0.0)


# backward compat — purana classify_image bhi rakhte hain
def classify_image(image_bytes: bytes) -> dict:
    image        = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image_tensor = cast(torch.Tensor, PREPROCESS(image))
    image_input  = image_tensor.unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        img_emb = MODEL.encode_image(image_input)
        img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
    labels     = list(TEXT_EMBEDDINGS.keys())
    text_stack = torch.stack([TEXT_EMBEDDINGS[l] for l in labels])
    sims       = (img_emb @ text_stack.T).squeeze(0)
    probs      = sims.softmax(dim=0).cpu().tolist()
    scores     = {lbl: round(float(p), 4) for lbl, p in zip(labels, probs)}
    best       = max(scores, key=lambda k: scores[k])
    return {"label": best, "confidence": scores[best], "scores": scores}
    '''