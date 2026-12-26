"""训练层:训练循环 + 验证 + 学习率调度 + 早停 + checkpoint。"""
import json
import random
from pathlib import Path

import numpy as np
import torch

from .config import Config, parse_args
from .data import get_loaders
from .model import SmallCNN, count_parameters


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def fit(cfg: Config) -> str:
    set_seed(cfg.seed)
    tr, va, _ = get_loaders(cfg)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = SmallCNN().to(dev)
    print(f"device={dev}  params={count_parameters(model):,}  smoke={cfg.smoke}")

    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    crit = torch.nn.CrossEntropyLoss()
    Path(cfg.ckpt_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.artifacts).mkdir(parents=True, exist_ok=True)

    best, bad, hist = float("inf"), 0, []
    for ep in range(1, cfg.epochs + 1):
        model.train()
        tot = 0.0
        for x, y in tr:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * y.size(0)

        model.eval()
        vloss, correct, n = 0.0, 0, 0
        with torch.no_grad():
            for x, y in va:
                x, y = x.to(dev), y.to(dev)
                out = model(x)
                vloss += crit(out, y).item() * y.size(0)
                correct += (out.argmax(1) == y).sum().item()
                n += y.size(0)
        vloss /= n
        vacc = correct / n
        sch.step(vloss)
        rec = {
            "epoch": ep,
            "train_loss": tot / len(tr.dataset),
            "val_loss": vloss,
            "val_acc": vacc,
            "lr": opt.param_groups[0]["lr"],
        }
        hist.append(rec)
        print(f"[ep {ep:02d}] train_loss={rec['train_loss']:.4f} "
              f"val_loss={vloss:.4f} val_acc={vacc:.4f} lr={rec['lr']:.2e}")

        if vloss < best - 1e-4:
            best, bad = vloss, 0
            torch.save({"state_dict": model.state_dict(), "cfg": vars(cfg)},
                       f"{cfg.ckpt_dir}/best.pt")
        else:
            bad += 1
            if bad >= cfg.patience:
                print(f"early stop at epoch {ep}")
                break

    torch.save({"state_dict": model.state_dict(), "cfg": vars(cfg)},
               f"{cfg.ckpt_dir}/last.pt")
    with open(f"{cfg.artifacts}/train_history.json", "w", encoding="utf-8") as f:
        json.dump(hist, f, indent=2)
    print(f"best val_loss={best:.4f}  checkpoint={cfg.ckpt_dir}/best.pt")
    return f"{cfg.ckpt_dir}/best.pt"


if __name__ == "__main__":
    fit(parse_args())
