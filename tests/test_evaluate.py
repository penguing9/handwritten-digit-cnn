import json

import pandas as pd
from torch.utils.data import DataLoader, TensorDataset

from src.evaluate import evaluate, infer


def test_metrics_keys_and_range(model, fake_batch, tmp_path):
    dl = DataLoader(TensorDataset(*fake_batch), batch_size=8)
    m = evaluate(model, dl, out_dir=str(tmp_path))
    for k in ["accuracy", "macro_f1", "top2_accuracy", "test_loss", "n_errors"]:
        assert k in m
    assert 0.0 <= m["accuracy"] <= 1.0
    assert m["top2_accuracy"] >= m["accuracy"]
    saved = json.load(open(tmp_path / "metrics.json", encoding="utf-8"))
    assert saved["n_errors"] == m["n_errors"]


def test_error_index_alignment(model, fake_batch, tmp_path):
    """回归:导出的每条误判 index 必须真实对应原样本。"""
    dl = DataLoader(TensorDataset(*fake_batch), batch_size=8, shuffle=False)
    m = evaluate(model, dl, out_dir=str(tmp_path))
    df = pd.read_csv(tmp_path / "misclassified.csv")
    P, y, _ = infer(model, dl)
    assert len(df) == m["n_errors"]
    for row in df.itertuples():
        assert y[row.index] != P[row.index].argmax()
        assert row.true == y[row.index]
        assert row.pred == P[row.index].argmax()


def test_artifacts_created(model, fake_batch, tmp_path):
    dl = DataLoader(TensorDataset(*fake_batch), batch_size=8)
    evaluate(model, dl, out_dir=str(tmp_path))
    for name in ["metrics.json", "cm_count.png", "cm_norm.png",
                 "misclassified.csv", "per_class.csv", "reject_curve.png"]:
        assert (tmp_path / name).exists(), name
