import logging
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, random_split

from ..models.base import BaseModel
from ..utils.device import get_device

logger = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    max_iters: int = 5_000
    eval_interval: int = 500
    eval_iters: int = 200
    learning_rate: float = 3e-4
    batch_size: int = 128
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    train_split: float = 0.9 # 10% for testing
    checkpoint_dir: str = "outputs/checkpoints"
    log_dir: str = "outputs/logs"
    compile: bool = False
    num_workers: int = 0  # set >0 on Linux/macOS
    wandb_project: str = "WeightLifting" 
    wandb_entity: str = "jkarancsi-cern"


class Trainer:
    def __init__(self, model: BaseModel, dataset: Dataset, cfg: TrainConfig) -> None:
        self.cfg = cfg
        self.device = get_device()

        n = len(dataset)
        n_train = int(n * cfg.train_split)
        train_ds, val_ds = random_split(dataset, [n_train, n - n_train])

        loader_kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers, pin_memory=self.device.type == "cuda")
        self.train_loader = DataLoader(train_ds, shuffle=True, **loader_kw)
        self.val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)

        self.model = model.to(self.device)
        if cfg.compile:
            try:
                self.model = torch.compile(self.model)
                logger.info("torch.compile enabled")
            except Exception as exc:
                logger.warning("torch.compile unavailable (%s); running eager", exc)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )
        self.use_amp = self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler(self.device.type) if self.use_amp else None
        self._wandb = None
        if cfg.wandb_project:
            try:
                import wandb
                self._wandb = wandb.init(
                    project=cfg.wandb_project,
                    entity=cfg.wandb_entity,
                    config=vars(cfg),
                )
            except ImportError:
                logger.warning("wandb not installed; skipping W&B logging")

    @torch.no_grad()
    def _estimate_loss(self) -> dict[str, float]:
        self.model.eval()
        results: dict[str, float] = {}
        for split, loader in (("train", self.train_loader), ("val", self.val_loader)):
            total, count = 0.0, 0
            for x, y in loader:
                if count >= self.cfg.eval_iters:
                    break
                x, y = x.to(self.device), y.to(self.device)
                _, loss = self.model(x, y)
                total += loss.item()
                count += 1
            results[split] = total / max(count, 1)
        self.model.train()
        return results

    def _step(self, x: torch.Tensor, y: torch.Tensor) -> float:
        x, y = x.to(self.device), y.to(self.device)
        if self.use_amp:
            with torch.amp.autocast(self.device.type):
                _, loss = self.model(x, y)
            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            _, loss = self.model(x, y)
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.optimizer.step()
        return loss.item()

    def load_checkpoint(self, path: str | Path) -> int:
        """Restore model + optimizer from a checkpoint. Returns the saved step number."""
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        raw = getattr(self.model, "_orig_mod", self.model)
        raw.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        step = ckpt["step"]
        logger.info(
            "Resumed from %s  (step %d, val_loss %.4f)",
            path, step, ckpt.get("val_loss", float("nan")),
        )
        return step

    def train(self, start_step: int = 0) -> None:
        Path(self.cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        self.model.train()
        data_iter = iter(self.train_loader)
        t0 = time.perf_counter()

        for step in range(start_step, self.cfg.max_iters):
            try:
                x, y = next(data_iter)
            except StopIteration:
                data_iter = iter(self.train_loader)
                x, y = next(data_iter)

            self._step(x, y)

            if step % self.cfg.eval_interval == 0 or step == self.cfg.max_iters - 1:
                losses = self._estimate_loss()
                elapsed = time.perf_counter() - t0
                logger.info(
                    "step %5d | train %.4f | val %.4f | %.1fs",
                    step, losses["train"], losses["val"], elapsed,
                )
                if self._wandb:
                    self._wandb.log({"step": step, **losses})

                ckpt_path = f"{self.cfg.checkpoint_dir}/ckpt_{step:05d}.pt"
                raw = getattr(self.model, "_orig_mod", self.model)
                torch.save({
                    "step": step,
                    "model_state_dict": raw.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "val_loss": losses["val"],
                }, ckpt_path)
                t0 = time.perf_counter()

        if self._wandb:
            self._wandb.finish()
