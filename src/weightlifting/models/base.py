from abc import ABC, abstractmethod
from pathlib import Path

import torch
import torch.nn as nn


class BaseModel(nn.Module, ABC):
    """Shared utilities every model inherits."""

    @abstractmethod
    def forward(self, *args, **kwargs): ...

    def num_parameters(self, trainable_only: bool = True) -> int:
        params = (
            (p for p in self.parameters() if p.requires_grad)
            if trainable_only
            else self.parameters()
        )
        return sum(p.numel() for p in params)

    def save_checkpoint(self, path: str | Path, **extra) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": self.state_dict(), **extra}, path)

    @classmethod
    def from_checkpoint(cls, path: str | Path, **model_kwargs) -> "BaseModel":
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(**model_kwargs)
        model.load_state_dict(ckpt["model_state_dict"])
        return model
