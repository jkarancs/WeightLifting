import pytest
import torch

from weightlifting.models.transformer import CharTransformer, TransformerConfig


@pytest.fixture
def cfg() -> TransformerConfig:
    return TransformerConfig(vocab_size=65, block_size=32, n_embd=64, n_head=4, n_layer=2, dropout=0.0)


def test_forward_no_targets(cfg):
    model = CharTransformer(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    logits, loss = model(x)
    assert logits.shape == (2, 16, cfg.vocab_size)
    assert loss is None


def test_forward_with_targets(cfg):
    model = CharTransformer(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    _, loss = model(x, y)
    assert loss is not None
    assert loss.item() > 0


def test_generate_length(cfg):
    model = CharTransformer(cfg)
    model.eval()
    x = torch.randint(0, cfg.vocab_size, (1, 8))
    out = model.generate(x, max_new_tokens=10, temperature=1.0)
    assert out.shape == (1, 18)


def test_generate_top_k(cfg):
    model = CharTransformer(cfg)
    model.eval()
    x = torch.randint(0, cfg.vocab_size, (1, 4))
    out = model.generate(x, max_new_tokens=5, top_k=10)
    assert out.shape == (1, 9)


def test_num_parameters(cfg):
    model = CharTransformer(cfg)
    assert model.num_parameters() > 0


def test_block_size_enforced(cfg):
    model = CharTransformer(cfg)
    too_long = torch.randint(0, cfg.vocab_size, (1, cfg.block_size + 1))
    with pytest.raises(AssertionError):
        model(too_long)
