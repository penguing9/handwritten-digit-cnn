"""推理层:单张图片 CLI 推理,支持置信度拒识。"""
import argparse

import torch
from PIL import Image

from .data import preprocess_pil
from .model import SmallCNN


def load_model(ckpt: str):
    m = SmallCNN()
    m.load_state_dict(torch.load(ckpt, map_location="cpu")["state_dict"])
    return m.eval()


def predict_one(image_path: str, model, tau: float = 0.9) -> dict:
    img = Image.open(image_path)
    with torch.no_grad():
        p = torch.softmax(model(preprocess_pil(img)), dim=1)[0]
    k, c = int(p.argmax()), float(p.max())
    return {"label": k, "confidence": round(c, 4), "uncertain": c < tau,
            "probs": [round(float(v), 4) for v in p]}


def main():
    p = argparse.ArgumentParser(description="单张手写数字图片识别")
    p.add_argument("--image", required=True)
    p.add_argument("--ckpt", default="checkpoints/best.pt")
    p.add_argument("--tau", type=float, default=0.9)
    a = p.parse_args()
    print(predict_one(a.image, load_model(a.ckpt), a.tau))


if __name__ == "__main__":
    main()
