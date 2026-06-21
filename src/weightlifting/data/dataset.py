import csv
import logging
from pathlib import Path
from urllib.request import urlretrieve

import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

_FITNESS_URL = (
    "https://huggingface.co/datasets/Rafay2003/FITNESS-RAG/raw/main/cleaned_megaGymDataset.csv"
)


class CharDataset(Dataset):
    """Character-level dataset built from a plain-text string."""

    def __init__(self, text: str, block_size: int) -> None:
        self.block_size = block_size
        self.chars = sorted(set(text))
        self.vocab_size = len(self.chars)
        self._stoi = {ch: i for i, ch in enumerate(self.chars)}
        self._itos = {i: ch for ch, i in self._stoi.items()}
        self._data = torch.tensor([self._stoi[c] for c in text], dtype=torch.long)

    def __len__(self) -> int:
        return len(self._data) - self.block_size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        chunk = self._data[idx : idx + self.block_size + 1]
        return chunk[:-1], chunk[1:]

    def encode(self, s: str) -> torch.Tensor:
        return torch.tensor([self._stoi[c] for c in s], dtype=torch.long)

    def decode(self, t: torch.Tensor) -> str:
        return "".join(self._itos[i] for i in t.tolist())

    @classmethod
    def from_file(cls, path: str | Path, block_size: int) -> "CharDataset":
        return cls(Path(path).read_text(encoding="utf-8"), block_size)

    @classmethod
    def from_csv_qa(
        cls,
        path: str | Path,
        block_size: int,
        query_col: str = "query",
        response_col: str = "response",
    ) -> "CharDataset":
        """Build a CharDataset from a Q&A CSV, skipping rows with empty responses.

        Each pair is formatted as:
            Q: <query>
            A: <response>
        separated by blank lines, producing a single text stream for char-level LM.
        """
        pairs: list[str] = []
        skipped = 0
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                q = row[query_col].strip()
                a = row[response_col].strip()
                if q and a:
                    pairs.append(f"Q: {q}\nA: {a}")
                else:
                    skipped += 1

        if skipped:
            logger.info("Skipped %d rows with empty responses", skipped)
        logger.info("Loaded %d Q&A pairs from %s", len(pairs), path)
        return cls("\n\n".join(pairs) + "\n", block_size)

    @classmethod
    def download_fitness(
        cls, block_size: int = 256, cache_dir: str = "data/raw"
    ) -> "CharDataset":
        """Download the fitness Q&A CSV, save a cleaned version, return a CharDataset.
        """
        cache = Path(cache_dir)
        cache.mkdir(parents=True, exist_ok=True)
        raw_path = cache / "fitness_raw.csv"
        cleaned_path = cache / "fitness_cleaned.csv"

        if not raw_path.exists():
            logger.info("Downloading fitness dataset...")
            urlretrieve(_FITNESS_URL, raw_path)
            logger.info("Saved raw CSV to %s", raw_path)

        if not cleaned_path.exists():
            kept, skipped = 0, 0
            with (
                open(raw_path, encoding="utf-8", newline="") as fin,
                open(cleaned_path, "w", encoding="utf-8", newline="") as fout,
            ):
                reader = csv.DictReader(fin)
                writer = csv.DictWriter(fout, fieldnames=reader.fieldnames)
                writer.writeheader()
                for row in reader:
                    if row["response"].strip():
                        writer.writerow(row)
                        kept += 1
                    else:
                        skipped += 1
            logger.info(
                "Cleaned CSV: kept %d rows, removed %d empty-response rows → %s",
                kept, skipped, cleaned_path,
            )

        return cls.from_csv_qa(cleaned_path, block_size)

