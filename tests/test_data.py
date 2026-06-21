import torch

from weightlifting.data.dataset import CharDataset

_TEXT = "hello world! " * 200   # enough characters to make a usable dataset


def test_len():
    ds = CharDataset(_TEXT, block_size=16)
    assert len(ds) == len(_TEXT) - 16


def test_item_shapes():
    ds = CharDataset(_TEXT, block_size=16)
    x, y = ds[0]
    assert x.shape == (16,)
    assert y.shape == (16,)


def test_targets_are_shifted():
    ds = CharDataset(_TEXT, block_size=16)
    x, y = ds[0]
    assert torch.equal(x[1:], y[:-1])


def test_encode_decode_roundtrip():
    ds = CharDataset(_TEXT, block_size=16)
    token = ds.encode("hello")
    assert ds.decode(token) == "hello"


def test_vocab_covers_all_chars():
    ds = CharDataset(_TEXT, block_size=8)
    assert ds.vocab_size == len(set(_TEXT))
