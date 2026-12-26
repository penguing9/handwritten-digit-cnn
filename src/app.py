"""服务层:FastAPI HTTP 接口。"""
import io

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

from .data import preprocess_pil
from .predict import load_model

app = FastAPI(title="Handwritten Digit CNN")
_model = None


def load(ckpt: str = "checkpoints/best.pt"):
    global _model
    if _model is None:
        _model = load_model(ckpt)
    return _model


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...), tau: float = 0.9):
    if file.content_type not in ("image/png", "image/jpeg"):
        raise HTTPException(415, "only png/jpeg supported")
    try:
        img = Image.open(io.BytesIO(await file.read()))
    except Exception:
        raise HTTPException(400, "invalid image")
    with torch.no_grad():
        p = torch.softmax(load()(preprocess_pil(img)), dim=1)[0]
    k, c = int(p.argmax()), float(p.max())
    return {"label": k, "confidence": round(c, 4), "uncertain": c < tau,
            "probs": [round(float(v), 4) for v in p]}
