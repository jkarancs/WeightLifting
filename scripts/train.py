#!/usr/bin/env python
"""Train a character-level transformer on megaGymDataset."""
import argparse
import logging
import sys
from pathlib import Path

# editable install not required: add src/ to path when running as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from weightlifting.data.dataset import CharDataset
from weightlifting.models.transformer import CharTransformer, TransformerConfig
from weightlifting.training.trainer import TrainConfig, Trainer
from weightlifting.utils.device import device_info
from weightlifting.utils.logging import setup_logging

log = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume",
        metavar="CHECKPOINT",
        help="Path to a .pt checkpoint to resume training from",
    )
    args = parser.parse_args()

    setup_logging()
    log.info("Device: %s", device_info())

    dataset = CharDataset.download_fitness(block_size=256)
    log.info("Dataset: %d samples  |  vocab size = %d", len(dataset), dataset.vocab_size)

    model_cfg = TransformerConfig(
        vocab_size=dataset.vocab_size,
        block_size=256,
        n_embd=384,
        n_head=6,
        n_layer=6,
        dropout=0.2,
    )
    model = CharTransformer(model_cfg)
    log.info("Model: %s parameters", f"{model.num_parameters():,}")

    train_cfg = TrainConfig(
        max_iters=5_000,
        eval_interval=500,
        batch_size=128,
        learning_rate=3e-4,
        wandb_project="WeightLifting",
        wandb_entity="jkarancsi-cern",
    )
    trainer = Trainer(model, dataset, train_cfg)

    start_step = 0
    if args.resume:
        start_step = trainer.load_checkpoint(args.resume) + 1

    trainer.train(start_step=start_step)
    log.info("Training complete.")


if __name__ == "__main__":
    main()
