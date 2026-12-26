"""数据层:MNIST 加载、划分、预处理,以及单张图片推理预处理。"""
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision import datasets, transforms

MEAN, STD = 0.1307, 0.3081


def get_loaders(cfg):
    """返回 (train_loader, val_loader, test_loader)。test 必须 shuffle=False。"""
    if cfg.smoke:
        g = torch.Generator().manual_seed(cfg.seed)

        def make(n):
            return TensorDataset(
                torch.randn(n, 1, 28, 28, generator=g),
                torch.randint(0, 10, (n,), generator=g),
            )

        tr, va, te = make(256), make(64), make(64)
    else:
        train_tf = transforms.Compose([
            transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize((MEAN,), (STD,)),
        ])
        eval_tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((MEAN,), (STD,)),
        ])
        full = datasets.MNIST(cfg.data_root, train=True, download=True, transform=train_tf)
        tr, va = random_split(
            full, [55000, 5000], generator=torch.Generator().manual_seed(cfg.seed)
        )
        # 验证集不做随机增强:用无增强的数据集副本
        va.dataset = datasets.MNIST(cfg.data_root, train=True, transform=eval_tf)
        te = datasets.MNIST(cfg.data_root, train=False, download=True, transform=eval_tf)

    return (
        DataLoader(tr, batch_size=cfg.batch_size, shuffle=True, num_workers=0),
        DataLoader(va, batch_size=256, shuffle=False, num_workers=0),
        DataLoader(te, batch_size=256, shuffle=False, num_workers=0),  # 关键:不打乱
    )


def preprocess_pil(img: Image.Image) -> torch.Tensor:
    """任意手写图片 -> [1,1,28,28],与 MNIST 分布对齐。"""
    g = ImageOps.grayscale(img)
    a = np.array(g)
    if a.mean() > 127:          # 白底黑字 -> 反色成黑底白字
        a = 255 - a
    ys, xs = np.where(a > 30)
    if len(xs) > 0:             # 裁剪前景(空白图则跳过)
        a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    im = Image.fromarray(a)
    im.thumbnail((20, 20), Image.LANCZOS)
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(im, ((28 - im.width) // 2, (28 - im.height) // 2))
    x = torch.from_numpy(np.array(canvas, dtype=np.float32) / 255.0)
    return ((x - MEAN) / STD).view(1, 1, 28, 28)
