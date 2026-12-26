import pytest
import torch

from src.model import SmallCNN, count_parameters


def test_output_shape(model, fake_batch):
    x, _ = fake_batch
    assert model(x).shape == (32, 10)


def test_no_nan_inf(model, fake_batch):
    assert torch.isfinite(model(fake_batch[0])).all()


def test_prob_sum_to_one(model, fake_batch):
    p = torch.softmax(model(fake_batch[0]), dim=1)
    assert torch.allclose(p.sum(1), torch.ones(32), atol=1e-5)


def test_eval_deterministic(model, fake_batch):
    """eval 模式下 Dropout 关闭,两次前向应完全一致。"""
    x = fake_batch[0]
    assert torch.equal(model(x), model(x))


def test_ckpt_roundtrip(model, fake_batch, tmp_path):
    f = tmp_path / "m.pt"
    torch.save({"state_dict": model.state_dict()}, f)
    m2 = SmallCNN().eval()
    m2.load_state_dict(torch.load(f)["state_dict"])
    assert torch.equal(model(fake_batch[0]), m2(fake_batch[0]))


def test_wrong_input_channels(model):
    """异常:3 通道输入应报错而不是静默出错。"""
    with pytest.raises(RuntimeError):
        model(torch.randn(4, 3, 28, 28))


def test_param_count_reasonable():
    assert 1e5 < count_parameters(SmallCNN()) < 1e6
