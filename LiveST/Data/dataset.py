"""PyTorch datasets and token-budget batch sampler for LiveST."""

from __future__ import annotations

import io
import random
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler


def _decode_image_bytes(raw: bytes | memoryview) -> torch.Tensor:
    """Decode encoded RGB image bytes into a uint8 tensor of shape `(3, H, W)`."""
    buf = io.BytesIO(bytes(raw))
    with Image.open(buf) as img:
        rgb = img.convert("RGB")
        arr = np.asarray(rgb, dtype=np.uint8)
    return torch.from_numpy(arr.copy()).permute(2, 0, 1).contiguous()


def _random_crop_triplet(
    im1: torch.Tensor,
    im2: torch.Tensor,
    im3: torch.Tensor,
    crop_hw: tuple[int, int],
    rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply the same random spatial crop `(crop_h, crop_w)` to all three HR frames."""
    _, h, w = im1.shape
    ch, cw = crop_hw
    if h < ch or w < cw:
        # Center-pad with reflection if a source image is smaller than the target crop.
        pad_h = max(0, ch - h)
        pad_w = max(0, cw - w)
        if pad_h > 0 or pad_w > 0:
            im1 = torch.nn.functional.pad(im1, (0, pad_w, 0, pad_h), mode="replicate")
            im2 = torch.nn.functional.pad(im2, (0, pad_w, 0, pad_h), mode="replicate")
            im3 = torch.nn.functional.pad(im3, (0, pad_w, 0, pad_h), mode="replicate")
        _, h, w = im1.shape

    top = rng.randint(0, h - ch) if h > ch else 0
    left = rng.randint(0, w - cw) if w > cw else 0
    return (
        im1[:, top : top + ch, left : left + cw],
        im2[:, top : top + ch, left : left + cw],
        im3[:, top : top + ch, left : left + cw],
    )


def _augment_triplet(
    im1: torch.Tensor,
    im2: torch.Tensor,
    im3: torch.Tensor,
    rng: random.Random,
    enable_temporal_flip: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Apply synchronized geometric flips and optional temporal reversal."""
    if rng.random() < 0.5:
        im1 = torch.flip(im1, dims=(2,))
        im2 = torch.flip(im2, dims=(2,))
        im3 = torch.flip(im3, dims=(2,))
    if rng.random() < 0.5:
        im1 = torch.flip(im1, dims=(1,))
        im2 = torch.flip(im2, dims=(1,))
        im3 = torch.flip(im3, dims=(1,))
    if rng.random() < 0.5:
        im1 = im1.transpose(1, 2).contiguous()
        im2 = im2.transpose(1, 2).contiguous()
        im3 = im3.transpose(1, 2).contiguous()

    flipped_time = False
    if enable_temporal_flip and rng.random() < 0.5:
        im1, im3 = im3, im1
        flipped_time = True
    return im1, im2, im3, flipped_time


def _discover_parquet_shards(data_dir: str | Path, split: str | None = None) -> list[Path]:
    """Find sorted `.parquet` shards inside `data_dir`, optionally filtered by split subdir."""
    root = Path(data_dir)
    if split is not None and (root / split).is_dir():
        root = root / split
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    shards = sorted(root.glob("*.parquet"))
    if not shards and split is not None:
        shards = sorted(Path(data_dir).glob(f"{split}*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No parquet shards found under {root}")
    return shards


class ParquetTripletDataset(Dataset[dict[str, Any]]):
    """Stream-friendly dataset reading HR triplet shards stored as encoded image bytes."""

    def __init__(
        self,
        data_dir: str | Path,
        split: str | None = "train",
        crop_sizes: Sequence[tuple[int, int]] | None = None,
        augment: bool = True,
        seed: int = 42,
        max_cached_shards: int = 1,
    ) -> None:
        self.shards = _discover_parquet_shards(data_dir, split=split)
        self.crop_sizes = [(int(h), int(w)) for h, w in crop_sizes] if crop_sizes else []
        self.augment = bool(augment)
        self.seed = int(seed)
        self.max_cached_shards = max(1, int(max_cached_shards))

        # Precompute shard row offsets without keeping decoded pixels in RAM.
        self._shard_offsets: list[int] = [0]
        self._shard_lengths: list[int] = []
        for shard_path in self.shards:
            num_rows = pq.read_metadata(shard_path).num_rows
            self._shard_lengths.append(num_rows)
            self._shard_offsets.append(self._shard_offsets[-1] + num_rows)

        self._cache: dict[int, Any] = {}
        self._cache_order: list[int] = []

    @property
    def shard_offsets(self) -> list[int]:
        """Return a copy of cumulative row offsets `[0, n0, n0+n1, ...]` across parquet shards."""
        return list(self._shard_offsets)

    def __len__(self) -> int:
        return self._shard_offsets[-1]

    def _locate(self, index: int) -> tuple[int, int]:
        if index < 0 or index >= len(self):
            raise IndexError(f"Index {index} out of range for dataset of size {len(self)}.")
        lo, hi = 0, len(self.shards) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if self._shard_offsets[mid] <= index < self._shard_offsets[mid + 1]:
                return mid, index - self._shard_offsets[mid]
            if index < self._shard_offsets[mid]:
                hi = mid - 1
            else:
                lo = mid + 1
        raise RuntimeError(f"Failed to locate shard for index {index}.")

    def _load_table(self, shard_idx: int) -> Any:
        if shard_idx in self._cache:
            return self._cache[shard_idx]

        table = pq.read_table(self.shards[shard_idx])
        self._cache[shard_idx] = table
        self._cache_order.append(shard_idx)
        while len(self._cache_order) > self.max_cached_shards:
            evict = self._cache_order.pop(0)
            self._cache.pop(evict, None)
        return table

    def __getitem__(self, item: int | tuple[int, tuple[int, int]]) -> dict[str, Any]:
        override_crop: tuple[int, int] | None = None
        if isinstance(item, tuple):
            index, override_crop = int(item[0]), (int(item[1][0]), int(item[1][1]))
        else:
            index = int(item)

        shard_idx, row_idx = self._locate(index)
        table = self._load_table(shard_idx)

        im1 = _decode_image_bytes(table["im1"][row_idx].as_py())
        im2 = _decode_image_bytes(table["im2"][row_idx].as_py())
        im3 = _decode_image_bytes(table["im3"][row_idx].as_py())

        col_names = set(table.column_names)
        t_val = float(table["t"][row_idx].as_py()) if "t" in col_names else 0.5
        sample_id = (
            str(table["sequence_id"][row_idx].as_py())
            if "sequence_id" in col_names
            else f"s{shard_idx:03d}_{row_idx:06d}"
        )

        rng = (
            random.Random((torch.initial_seed() + index) % (2**32))
            if self.augment
            else random.Random(self.seed + index)
        )
        crop_hw = override_crop
        if crop_hw is None and self.crop_sizes:
            crop_hw = self.crop_sizes[rng.randrange(len(self.crop_sizes))]
        if crop_hw is not None:
            im1, im2, im3 = _random_crop_triplet(im1, im2, im3, crop_hw, rng)

        if self.augment:
            im1, im2, im3, flipped_time = _augment_triplet(im1, im2, im3, rng)
            if flipped_time:
                t_val = 1.0 - t_val

        return {
            "im1": im1,
            "im2": im2,
            "im3": im3,
            "t": t_val,
            "sample_id": sample_id,
        }


class VideoEvalDataset(Dataset[dict[str, Any]]):
    """Full-resolution evaluation dataset reading parquet triplet shards."""

    def __init__(self, data_dir: str | Path, split: str | None = None) -> None:
        self.shards = _discover_parquet_shards(data_dir, split=split)
        self._shard_offsets: list[int] = [0]
        for shard_path in self.shards:
            num_rows = pq.read_metadata(shard_path).num_rows
            self._shard_offsets.append(self._shard_offsets[-1] + num_rows)
        self._cached_idx: int = -1
        self._cached_table: Any = None

    def __len__(self) -> int:
        return self._shard_offsets[-1]

    def _locate(self, index: int) -> tuple[int, int]:
        if index < 0 or index >= len(self):
            raise IndexError(f"Index {index} out of range for eval dataset of size {len(self)}.")
        for shard_idx in range(len(self.shards)):
            if self._shard_offsets[shard_idx] <= index < self._shard_offsets[shard_idx + 1]:
                return shard_idx, index - self._shard_offsets[shard_idx]
        raise RuntimeError(f"Failed to locate eval shard for index {index}.")

    def __getitem__(self, index: int) -> dict[str, Any]:
        shard_idx, row_idx = self._locate(int(index))
        if shard_idx != self._cached_idx:
            self._cached_table = pq.read_table(self.shards[shard_idx])
            self._cached_idx = shard_idx

        table = self._cached_table
        col_names = set(table.column_names)
        im1 = _decode_image_bytes(table["im1"][row_idx].as_py())
        im2 = _decode_image_bytes(table["im2"][row_idx].as_py())
        im3 = _decode_image_bytes(table["im3"][row_idx].as_py())
        t_val = float(table["t"][row_idx].as_py()) if "t" in col_names else 0.5
        sample_id = (
            str(table["sequence_id"][row_idx].as_py())
            if "sequence_id" in col_names
            else f"eval_{index:06d}"
        )
        clip_name = str(table["clip_name"][row_idx].as_py()) if "clip_name" in col_names else "default"

        return {
            "im1": im1,
            "im2": im2,
            "im3": im3,
            "t": t_val,
            "sample_id": sample_id,
            "clip_name": clip_name,
        }


class TokenBudgetBatchSampler(Sampler[list[tuple[int, tuple[int, int]]]]):
    """Group samples into variable-length batches bounded by a trunk token budget.

    Each yielded batch is a list of `(sample_idx, (crop_h, crop_w))` tuples so the
    dataset receives synchronized per-sample crop dimensions while packing multiple
    crop sizes into the same varlen batch.
    """

    def __init__(
        self,
        num_samples: int,
        crop_sizes: Sequence[tuple[int, int]],
        token_budget: int = 16384,
        track: str = "A",
        patch_size: int = 4,
        seed: int = 42,
        shuffle: bool = True,
        drop_last: bool = False,
        shard_offsets: Sequence[int] | None = None,
        shard_window: int = 1,
    ) -> None:
        if num_samples < 0:
            raise ValueError(f"num_samples must be non-negative, got {num_samples}.")
        if not crop_sizes:
            raise ValueError("crop_sizes must be non-empty.")
        if token_budget <= 0:
            raise ValueError(f"token_budget must be positive, got {token_budget}.")
        if shard_window < 1:
            raise ValueError(f"shard_window must be >= 1, got {shard_window}.")

        self.num_samples = int(num_samples)
        self.crop_sizes = [(int(h), int(w)) for h, w in crop_sizes]
        self.token_budget = int(token_budget)
        self.track = track
        self.patch_size = int(patch_size)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.shard_window = int(shard_window)
        if shard_offsets is not None:
            offs = [int(x) for x in shard_offsets]
            if self.num_samples > 0 and (len(offs) < 2 or offs[-1] != self.num_samples):
                raise ValueError(
                    f"shard_offsets must end with num_samples ({self.num_samples}), got {offs}."
                )
            self.shard_offsets: list[int] | None = offs
        else:
            self.shard_offsets = None
        self.epoch = 0
        self.cursor = 0

    def _tokens_for_crop(self, crop_hw: tuple[int, int]) -> int:
        """Estimate trunk token count for a single paired sample (2 frames)."""
        h_hr, w_hr = crop_hw
        scale = 4 if self.track == "A" else 2
        h_lr_p = (h_hr // scale) // self.patch_size
        w_lr_p = (w_hr // scale) // self.patch_size
        if self.track == "A":
            h_tr, w_tr = h_lr_p, w_lr_p
        else:
            h_tr, w_tr = (h_lr_p + 1) // 2, (w_lr_p + 1) // 2
        return 2 * max(1, h_tr) * max(1, w_tr)

    def set_epoch(self, epoch: int, reset_cursor: bool | None = None) -> None:
        next_epoch = int(epoch)
        should_reset = reset_cursor is True or (reset_cursor is None and next_epoch != self.epoch)
        self.epoch = next_epoch
        if should_reset:
            self.cursor = 0

    def state_dict(self) -> dict[str, int]:
        return {"epoch": self.epoch, "cursor": self.cursor}

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.epoch = int(state.get("epoch", 0))
        self.cursor = int(state.get("cursor", 0))

    def _build_batches(self) -> list[list[tuple[int, tuple[int, int]]]]:
        rng = random.Random(self.seed + self.epoch)
        if self.shard_offsets is not None and len(self.shard_offsets) >= 2:
            shard_groups = [
                list(range(self.shard_offsets[i], self.shard_offsets[i + 1]))
                for i in range(len(self.shard_offsets) - 1)
                if self.shard_offsets[i + 1] > self.shard_offsets[i]
            ]
            if self.shuffle:
                rng.shuffle(shard_groups)
            index_windows: list[list[int]] = []
            for start in range(0, len(shard_groups), self.shard_window):
                window_indices: list[int] = []
                for grp in shard_groups[start : start + self.shard_window]:
                    window_indices.extend(grp)
                if self.shuffle:
                    rng.shuffle(window_indices)
                index_windows.append(window_indices)
        else:
            indices = list(range(self.num_samples))
            if self.shuffle:
                rng.shuffle(indices)
            index_windows = [indices]

        batches: list[list[tuple[int, tuple[int, int]]]] = []
        for window_indices in index_windows:
            current_batch: list[tuple[int, tuple[int, int]]] = []
            current_tokens = 0
            for idx in window_indices:
                crop_hw = self.crop_sizes[rng.randrange(len(self.crop_sizes))]
                cost = self._tokens_for_crop(crop_hw)
                if current_batch and current_tokens + cost > self.token_budget:
                    batches.append(current_batch)
                    current_batch = []
                    current_tokens = 0
                current_batch.append((idx, crop_hw))
                current_tokens += cost
            if current_batch and not self.drop_last:
                batches.append(current_batch)
        return batches

    def __len__(self) -> int:
        return len(self._build_batches())

    def __iter__(self) -> Iterator[list[tuple[int, tuple[int, int]]]]:
        batches = self._build_batches()
        start = min(self.cursor, len(batches))
        for i in range(start, len(batches)):
            self.cursor = i + 1
            yield batches[i]
        self.cursor = 0
