"""评估层:总体指标、分类别指标、混淆矩阵、误判样本导出、训练曲线、拒识曲线。"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    top_k_accuracy_score,
)

LABELS = list(range(10))


@torch.no_grad()
def infer(model, loader, device="cpu"):
    """返回 (概率矩阵 P, 真实标签 y, 平均交叉熵 loss)。"""
    model.eval().to(device)
    probs, ys, total = [], [], 0.0
    crit = torch.nn.CrossEntropyLoss(reduction="sum")
    for x, y in loader:
        out = model(x.to(device))
        total += crit(out, y.to(device)).item()
        ys.append(y.numpy())
        probs.append(torch.softmax(out, dim=1).cpu().numpy())
    return np.concatenate(probs), np.concatenate(ys), total / len(loader.dataset)


def plot_confusion(y, pred, acc, out_dir):
    for norm, tag in [(None, "count"), ("true", "norm")]:
        cm = confusion_matrix(y, pred, labels=LABELS, normalize=norm)
        fig, ax = plt.subplots(figsize=(7, 6))
        ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(
            ax=ax, cmap="Blues", colorbar=False,
            values_format=".3f" if norm else "d")
        ax.set_title(f"Confusion Matrix ({tag})  acc={acc:.4f}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        plt.tight_layout()
        plt.savefig(f"{out_dir}/cm_{tag}.png", dpi=180)
        plt.close(fig)


def plot_error_grid(raw, indices, y, pred, conf, title, fname, out_dir):
    n = min(15, len(indices))
    if n == 0 or raw is None:
        return
    fig, axes = plt.subplots(3, 5, figsize=(11, 7))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), indices[:n]):
        ax.imshow(raw[i], cmap="gray")
        ax.set_title(f"T:{y[i]} P:{pred[i]}\np={conf[i]:.2f} #{i}",
                     fontsize=9, color="crimson")
    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/{fname}", dpi=180)
    plt.close(fig)


def plot_history(out_dir):
    p = Path(out_dir) / "train_history.json"
    if not p.exists():
        return
    h = json.load(open(p, encoding="utf-8"))
    ep = [r["epoch"] for r in h]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(ep, [r["train_loss"] for r in h], "o-", label="train loss")
    axes[0].plot(ep, [r["val_loss"] for r in h], "s-", label="val loss")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss")
    axes[0].legend(); axes[0].grid(alpha=0.3); axes[0].set_title("Loss curve")
    axes[1].plot(ep, [r["val_acc"] for r in h], "o-", color="green")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("val accuracy")
    axes[1].grid(alpha=0.3); axes[1].set_title("Validation accuracy")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/training_curves.png", dpi=180)
    plt.close(fig)


def plot_reject_curve(y, pred, conf, out_dir):
    taus = np.linspace(0.5, 0.999, 60)
    cov, acc = [], []
    for t in taus:
        keep = conf >= t
        cov.append(keep.mean() * 100)
        acc.append((pred[keep] == y[keep]).mean() * 100 if keep.any() else 100.0)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(cov, acc)
    ax.set_xlabel("Coverage (%)"); ax.set_ylabel("Accuracy on accepted (%)")
    ax.set_title("Reject option: coverage vs accuracy")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/reject_curve.png", dpi=180)
    plt.close(fig)
    return {"coverage_at_0.9": float((conf >= 0.9).mean()),
            "accuracy_at_0.9": float((pred[conf >= 0.9] == y[conf >= 0.9]).mean())}


def evaluate(model, loader, out_dir="artifacts", device="cpu", raw=None):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    P, y, loss = infer(model, loader, device)
    pred, conf = P.argmax(1), P.max(1)
    rep = classification_report(y, pred, labels=LABELS, digits=4,
                                output_dict=True, zero_division=0)
    m = {
        "n_samples": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "test_loss": float(loss),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "top2_accuracy": float(top_k_accuracy_score(y, P, k=2, labels=LABELS)),
        "n_errors": int((y != pred).sum()),
        "per_class": rep,
    }

    plot_confusion(y, pred, m["accuracy"], out_dir)
    plot_history(out_dir)
    m["reject"] = plot_reject_curve(y, pred, conf, out_dir)

    idx = np.where(y != pred)[0]
    t2 = np.argsort(-P, axis=1)[:, :2]
    df = pd.DataFrame({
        "index": idx,
        "true": y[idx],
        "pred": pred[idx],
        "conf_pred": conf[idx],
        "conf_true": P[idx, y[idx]],
        "margin": P[idx, t2[idx, 0]] - P[idx, t2[idx, 1]],
    })
    df.to_csv(f"{out_dir}/misclassified.csv", index=False)
    pairs = (df["true"].astype(str) + "->" + df["pred"].astype(str)).value_counts()
    if len(pairs) > 0:
        fig, ax = plt.subplots(figsize=(6, 4))
        pairs.head(10).plot.barh(ax=ax, color="steelblue")
        ax.invert_yaxis()
        ax.set_xlabel("error count")
        ax.set_ylabel("true -> predicted")
        ax.set_title("Top-10 confusion pairs")
        plt.tight_layout()
        plt.savefig(f"{out_dir}/error_pairs.png", dpi=180)
        plt.close(fig)

    pairs.head(10).to_csv(f"{out_dir}/top_confusions.csv", header=["count"])
    pd.DataFrame(rep).T.to_csv(f"{out_dir}/per_class.csv")

    plot_error_grid(raw, df.sort_values("conf_pred", ascending=False)["index"].values,
                    y, pred, conf, "Misclassified - high confidence (model defects)",
                    "errors_high_conf.png", out_dir)
    plot_error_grid(raw, df.sort_values("conf_pred")["index"].values,
                    y, pred, conf, "Misclassified - low confidence (ambiguous)",
                    "errors_low_conf.png", out_dir)

    m["top_confusions"] = {k: int(v) for k, v in pairs.head(10).items()}
    with open(f"{out_dir}/metrics.json", "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in m.items() if k != "per_class"},
                     indent=2, ensure_ascii=False))
    return m


def main():
    from torchvision import datasets

    from .config import Config
    from .data import get_loaders
    from .model import SmallCNN

    p = argparse.ArgumentParser(description="评估并导出指标与误判样本")
    p.add_argument("--ckpt", default="checkpoints/best.pt")
    p.add_argument("--data-root", default="data")
    p.add_argument("--out", default="artifacts")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()

    cfg = Config(smoke=a.smoke, data_root=a.data_root)
    _, _, te = get_loaders(cfg)
    model = SmallCNN()
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu")["state_dict"])
    raw = None if a.smoke else datasets.MNIST(a.data_root, train=False).data.numpy()
    evaluate(model, te, out_dir=a.out, raw=raw)


if __name__ == "__main__":
    main()
