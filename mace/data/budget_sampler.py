import hashlib
import logging
import os
from typing import Iterator, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Sampler

from mace.data.hdf5_dataset import HDF5Dataset
from mace.tools.utils import get_cache_dir


class BudgetBatchSampler(Sampler[List[int]]):
    """Batches filled up to a number of atoms and/or of edges.

    Each epoch the structures are shuffled and then taken in that order: a batch
    is closed when the next structure would take it over ``max_atoms`` or
    ``max_edges``. Every structure is in exactly one batch per epoch. A structure
    that is over a budget by itself gets a batch of its own. The shuffles are
    reproducible from ``seed``.
    """

    def __init__(
        self,
        num_atoms: np.ndarray,
        num_edges: Optional[np.ndarray] = None,
        max_atoms: Optional[int] = None,
        max_edges: Optional[int] = None,
        seed: int = 0,
        shuffle: bool = True,
    ) -> None:
        super().__init__()
        if max_atoms is None and max_edges is None:
            raise ValueError("BudgetBatchSampler needs max_atoms or max_edges")
        if max_edges is not None and num_edges is None:
            raise ValueError("max_edges needs the number of edges of the structures")
        self.num_atoms = np.asarray(num_atoms, dtype=np.int64)
        self.num_edges = (
            np.zeros_like(self.num_atoms)
            if num_edges is None
            else np.asarray(num_edges, dtype=np.int64)
        )
        if self.num_edges.shape != self.num_atoms.shape:
            raise ValueError("num_atoms and num_edges must have the same length")
        self.max_atoms = np.inf if max_atoms is None else max_atoms
        self.max_edges = np.inf if max_edges is None else max_edges
        self.shuffle = shuffle
        self.generator = torch.Generator().manual_seed(seed)

    def _batches(self, generator: torch.Generator) -> List[List[int]]:
        size = len(self.num_atoms)
        order = (
            torch.randperm(size, generator=generator).tolist()
            if self.shuffle
            else range(size)
        )
        atoms_of, edges_of = self.num_atoms.tolist(), self.num_edges.tolist()
        batches: List[List[int]] = []
        batch: List[int] = []
        atoms = edges = 0
        for index in order:
            if batch and (
                atoms + atoms_of[index] > self.max_atoms
                or edges + edges_of[index] > self.max_edges
            ):
                batches.append(batch)
                batch, atoms, edges = [], 0, 0
            batch.append(index)
            atoms += atoms_of[index]
            edges += edges_of[index]
        if batch:
            batches.append(batch)
        return batches

    def __iter__(self) -> Iterator[List[int]]:
        return iter(self._batches(self.generator))

    def __len__(self) -> int:
        # the number of batches of the next epoch, without drawing it
        ahead = torch.Generator()
        ahead.set_state(self.generator.get_state())
        return len(self._batches(ahead))


def _atoms_and_edges(items) -> torch.Tensor:
    return torch.tensor(
        [[item.num_nodes, item.edge_index.shape[1]] for item in items],
        dtype=torch.long,
    )


def _scan(dataset: Dataset, num_workers: int) -> np.ndarray:
    loader = DataLoader(
        dataset,
        batch_size=256,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=_atoms_and_edges,
    )
    return torch.cat(list(loader)).numpy()


def _hdf5_sizes(dataset: HDF5Dataset, num_workers: int) -> np.ndarray:
    """Sizes of the structures of an HDF5 file, kept in the cache for the next run."""
    path = os.path.realpath(dataset.file_path)
    stat = os.stat(path)
    key = f"{path}|{stat.st_size}|{stat.st_mtime_ns}|{float(dataset.r_max)!r}"
    cache = (
        get_cache_dir()
        / "structure_sizes"
        / (hashlib.sha256(key.encode()).hexdigest()[:24] + ".npy")
    )
    if cache.is_file():
        sizes = np.load(cache)
        if len(sizes) == len(dataset):
            return sizes
    sizes = _scan(dataset, num_workers)
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        partial = cache.with_suffix(f".{os.getpid()}.npy")
        np.save(partial, sizes)
        os.replace(partial, cache)
    except OSError as error:
        logging.warning(f"Could not cache the sizes of {path}: {error}")
    return sizes


def _sizes(dataset, num_workers: int) -> np.ndarray:
    if isinstance(dataset, ConcatDataset):
        return np.concatenate([_sizes(part, num_workers) for part in dataset.datasets])
    if isinstance(dataset, HDF5Dataset):
        return _hdf5_sizes(dataset, num_workers)
    if isinstance(dataset, list):
        return _atoms_and_edges(dataset).numpy()
    return _scan(dataset, num_workers)


def dataset_sizes(dataset, num_workers: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Number of atoms and of edges of every structure of a dataset, by index.

    HDF5 files are read once, their graphs built as for training; the counts are
    then kept in MACE's cache folder and found again as long as the file and the
    cutoff do not change.
    """
    sizes = _sizes(dataset, num_workers).reshape(-1, 2)
    return sizes[:, 0], sizes[:, 1]
