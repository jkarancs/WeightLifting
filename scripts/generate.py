#!/usr/bin/env python
"""Load a checkpoint and sample text from the trained model."""

import argparse

import torch

from weightlifting.data.dataset import CharDataset
from weightlifting.models.transformer import CharTransformer, TransformerConfig
from weightlifting.utils.device import get_device


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", help="Path to a .pt checkpoint file")
    parser.add_argument("--prompt", default="\n", help="Seed text")
    parser.add_argument("--tokens", type=int, default=500, help="Tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=200)
    args = parser.parse_args()

    device = get_device()
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)

    dataset = CharDataset.download_fitness(block_size=256)
    model_cfg = TransformerConfig(vocab_size=dataset.vocab_size, block_size=256,
                                   n_embd=384, n_head=6, n_layer=6, dropout=0.0)
    model = CharTransformer(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    ctx = dataset.encode(args.prompt).unsqueeze(0).to(device)
    out = model.generate(ctx, max_new_tokens=args.tokens,
                         temperature=args.temperature, top_k=args.top_k)
    print(dataset.decode(out[0]))


if __name__ == "__main__":
    main()
