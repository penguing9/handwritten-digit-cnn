import numpy as np
import torch
from PIL import Image
from torch.utils.data.sampler import SequentialSampler

from src.config import Config
from src.data import get_loaders, preprocess_pil


def _canvas(fg=255, bg=0, box=(15, 45, 25, 35)):
    a = np.full((60, 60), bg, np.uint8)
    r0, r1, c0, c1 = box
    a[r0:r1, c0:c1] = fg
    return Image.fromarray(a)


def test_preprocess_shape_and_dtype():
    """契约:输出必须是 [1,1,28,28] 的有限 float32。"""
    x = preprocess_pil(_canvas())
    assert x.shape == (1, 1, 28, 28)
    assert x.dtype == torch.float32
    assert torch.isfinite(x).all()


def test_invert_white_background():
    """白底黑字与黑底白字应得到等价输入。"""
    a = preprocess_pil(_canvas(fg=255, bg=0))
    b = preprocess_pil(_canvas(fg=0, bg=255))
    assert torch.allclose(a, b, atol=1e-4)


def test_blank_image_no_crash():
    """边界:全空白图不能崩溃。"""
    x = preprocess_pil(Image.new("L", (40, 40), 0))
    assert x.shape == (1, 1, 28, 28)
    assert torch.isfinite(x).all()


def test_extreme_aspect_ratio():
    """边界:极端长宽比图片。"""
    x = preprocess_pil(Image.fromarray(np.full((200, 5), 255, np.uint8)))
    assert x.shape == (1, 1, 28, 28)


def test_translation_metamorphic():
    """蜕变测试:整体平移后,因裁剪+居中,预处理结果应完全一致。"""
    a = preprocess_pil(_canvas(box=(15, 45, 25, 35)))
    b = preprocess_pil(_canvas(box=(17, 47, 27, 37)))
    assert torch.allclose(a, b, atol=1e-5)


def test_test_loader_not_shuffled():
    """回归测试:test_loader 必须顺序采样,否则误判 index 与原图错位。"""
    _, _, te = get_loaders(Config(smoke=True))
    assert isinstance(te.sampler, SequentialSampler)
