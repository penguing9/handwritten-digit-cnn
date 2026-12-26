"""全局配置:所有超参集中管理,便于复现与 CI。"""
import argparse
from dataclasses import dataclass


@dataclass
class Config:
    data_root: str = "data"
    ckpt_dir: str = "checkpoints"
    artifacts: str = "artifacts"
    epochs: int = 12
    batch_size: int = 128
    lr: float = 1e-3
    seed: int = 42
    patience: int = 4
    smoke: bool = False  # True 时用合成数据,不联网,供 CI/单测使用


def parse_args() -> Config:
    p = argparse.ArgumentParser(description="训练手写数字识别 CNN")
    p.add_argument("--data-root", default="data")
    p.add_argument("--ckpt-dir", default="checkpoints")
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    return Config(**vars(p.parse_args()))
