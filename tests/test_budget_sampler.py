import h5py
import numpy as np
import pytest
import torch
from ase.build import bulk, molecule

from mace.data import (
    AtomicData,
    BudgetBatchSampler,
    HDF5Dataset,
    config_from_atoms,
    dataset_sizes,
    save_configurations_as_HDF5,
)
from mace.tools import AtomicNumberTable, torch_geometric


def _sizes(seed=0, count=500):
    rng = np.random.default_rng(seed)
    atoms = rng.integers(1, 200, size=count)
    edges = atoms * rng.integers(20, 90, size=count)
    return atoms, edges


def test_every_structure_once_within_the_budgets():
    atoms, edges = _sizes()
    sampler = BudgetBatchSampler(atoms, edges, max_atoms=600, max_edges=30000, seed=3)
    for _ in range(3):
        batches = list(sampler)
        assert sorted(i for batch in batches for i in batch) == list(range(len(atoms)))
        for batch in batches:
            if len(batch) > 1:
                assert atoms[batch].sum() <= 600
                assert edges[batch].sum() <= 30000
        # no batch could have taken the first structure of the next one
        for batch, following in zip(batches, batches[1:]):
            first = following[0]
            assert (
                atoms[batch].sum() + atoms[first] > 600
                or edges[batch].sum() + edges[first] > 30000
            )


def test_a_structure_over_the_budget_is_a_batch_of_its_own():
    atoms = np.array([10, 900, 10, 10])
    batches = list(BudgetBatchSampler(atoms, max_atoms=100, shuffle=False))
    assert batches == [[0], [1], [2, 3]]


def test_shuffles_are_reproducible_and_change_with_the_epoch():
    atoms, edges = _sizes()
    first = BudgetBatchSampler(atoms, edges, max_atoms=600, seed=7)
    second = BudgetBatchSampler(atoms, edges, max_atoms=600, seed=7)
    other = BudgetBatchSampler(atoms, edges, max_atoms=600, seed=8)
    epoch_0, epoch_1 = list(first), list(first)
    assert epoch_0 == list(second)
    assert epoch_1 == list(second)
    assert epoch_0 != epoch_1
    assert epoch_0 != list(other)


def test_len_is_the_number_of_batches_of_the_next_epoch():
    atoms, edges = _sizes()
    sampler = BudgetBatchSampler(atoms, edges, max_edges=20000, seed=1)
    for _ in range(3):
        expected = len(sampler)
        assert len(list(sampler)) == expected


def test_a_budget_is_required():
    atoms, edges = _sizes()
    with pytest.raises(ValueError):
        BudgetBatchSampler(atoms, edges)
    with pytest.raises(ValueError):
        BudgetBatchSampler(atoms, max_edges=100)


def test_sizes_of_a_dataset_and_batches_through_the_loader(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    structures = [
        molecule("H2O"),
        bulk("Cu", cubic=True) * (2, 2, 2),
        molecule("CH4"),
    ] * 4
    table = AtomicNumberTable([1, 6, 8, 29])
    configs = [config_from_atoms(atoms) for atoms in structures]
    in_memory = [AtomicData.from_config(c, z_table=table, cutoff=3.0) for c in configs]
    path = tmp_path / "structures.h5"
    with h5py.File(str(path), "w") as handle:
        save_configurations_as_HDF5(configs, 0, handle)
    on_disk = HDF5Dataset(str(path), z_table=table, r_max=3.0)

    expected_atoms = [len(atoms) for atoms in structures]
    expected_edges = [item.edge_index.shape[1] for item in in_memory]
    for dataset in (
        in_memory,
        on_disk,
        on_disk,
    ):  # the second read of the file is from the cache
        num_atoms, num_edges = dataset_sizes(dataset)
        assert num_atoms.tolist() == expected_atoms
        assert num_edges.tolist() == expected_edges
    assert (
        len(list((tmp_path / "cache" / "mace" / "structure_sizes").glob("*.npy"))) == 1
    )

    both = torch.utils.data.ConcatDataset([on_disk, in_memory])
    num_atoms, num_edges = dataset_sizes(both)
    assert num_atoms.tolist() == expected_atoms * 2
    sampler = BudgetBatchSampler(num_atoms, num_edges, max_atoms=40, seed=0)
    loader = torch_geometric.dataloader.DataLoader(dataset=both, batch_sampler=sampler)
    seen = 0
    for batch in loader:
        assert batch.num_graphs == 1 or batch.num_nodes <= 40
        seen += batch.num_graphs
    assert seen == len(both)
