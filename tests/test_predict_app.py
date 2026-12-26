import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from src import app as app_module
from src.predict import load_model, predict_one


def _png_bytes():
    a = np.zeros((60, 60), np.uint8)
    a[15:45, 25:35] = 255
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    return buf.getvalue()


def test_predict_one(tmp_path, tmp_ckpt):
    a = np.zeros((60, 60), np.uint8)
    a[15:45, 25:35] = 255
    f = tmp_path / "d.png"
    Image.fromarray(a).save(f)
    r = predict_one(str(f), load_model(tmp_ckpt), tau=0.9)
    assert 0 <= r["label"] <= 9
    assert 0.0 <= r["confidence"] <= 1.0
    assert isinstance(r["uncertain"], bool)
    assert len(r["probs"]) == 10



def test_health():
    client = TestClient(app_module.app)
    assert client.get("/health").json() == {"status": "ok"}


def test_bad_content_type():
    client = TestClient(app_module.app)
    r = client.post("/predict", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_broken_image():
    client = TestClient(app_module.app)
    r = client.post("/predict", files={"file": ("a.png", b"notanimage", "image/png")})
    assert r.status_code == 400


def test_predict_ok(tmp_ckpt):
    app_module.load(tmp_ckpt)
    client = TestClient(app_module.app)
    r = client.post("/predict", files={"file": ("d.png", _png_bytes(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["label"] <= 9 and len(body["probs"]) == 10
