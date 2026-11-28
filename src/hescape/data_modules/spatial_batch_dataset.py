import os
from functools import partial
from pathlib import Path
from typing import Any, Literal

import anndata as ad
import numpy as np
import torch
import torchvision.transforms.v2 as T
import zarr
from annbatch.abc import Sampler
from annbatch.samplers import DistributedSampler
from pytorch_lightning import LightningDataModule
from spatialbatch import Loader, SpatialDatasetCollection
from spatialbatch.samplers import RandomSampler, SequentialSampler
from torch.utils.data import DataLoader

from hescape.constants import DatasetEnum
from hescape.data_modules.image_gexp_dataset import TRANSFORMS, build_gene_transform

UINT8_MAX = 255.0
TEST_SAMPLERS = ("sequential", "shuffled", "interleaved")


class InterleavedSampler(Sampler):
    """
    Batches of every ``world_size``-th spot of a fixed order, as torch's ``DistributedSampler(shuffle=False)`` hands
    them to a ``DataLoader``: rank ``r`` gets ``order[r::world_size]`` and splits it into consecutive batches.

    The order is truncated to a multiple of ``world_size`` (torch pads it with repeated spots instead), so every rank
    yields the same number of batches; the last one may be partial. Each request loads its rows in ascending order and
    ``splits`` restore the interleaved batches.
    """

    def __init__(self, order: np.ndarray, batch_size: int, rank: int, world_size: int, batches_per_request: int):
        """
        Args:
            order (np.ndarray): Loader rows ``(n_obs,)`` in the order the spots are interleaved in.
            batch_size (int): Number of spots per batch and rank.
            rank (int): Rank of this process.
            world_size (int): Number of processes.
            batches_per_request (int): Number of batches loaded per request.
        """
        self.order = order[: len(order) // world_size * world_size]
        self.rows = self.order[rank::world_size]
        self._batch_size = batch_size
        self.batches_per_request = batches_per_request

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def shuffle(self) -> bool:
        return False

    def n_batches(self, n_obs: int) -> int:
        return -(-len(self.rows) // self._batch_size)

    def validate(self, n_obs: int) -> None:
        if self.order.max() >= n_obs:
            raise ValueError(f"the interleaved order indexes rows beyond the loader's {n_obs} observations")

    def _sample(self, n_obs: int):
        step = self._batch_size * self.batches_per_request
        for start in range(0, len(self.rows), step):
            rows = self.rows[start : start + step]
            requests = np.sort(rows)
            positions = np.searchsorted(requests, rows)
            splits = [positions[i : i + self._batch_size] for i in range(0, len(rows), self._batch_size)]
            yield {"requests": requests, "splits": splits}


class SpatialBatchDataModule(LightningDataModule):
    def __init__(
        self,
        train_collection: str | Path,
        val_collection: str | Path,
        test_collection: str | Path,
        gene_reference_path: str | Path,
        gene_enc_path: str | Path,
        img_model_name: Literal["ctranspath", "densenet", "uni", "optimus", "conch", "gigapath", "h0-mini"] | str,
        gene_model_name: Literal["drvi", "nicheformer", "scFoundation", "generic"] | str,
        image_key: str = "he_image_aligned",
        batch_size: int = 64,
        chunk_size: int = 32,
        preload_nchunks: int = 128,
        num_workers: int = 0,
        pin_memory: bool = True,
        seed: int = 42,
        augment: bool = True,
        test_sampler: str = "sequential",
        **kwargs: Any,
    ):
        """
        Initializes the datamodule streaming spatialbatch collections for contrastive image/gene pretraining.

        Each rank reads a fixed, contiguous shard of every collection, so ``batch_size`` is per rank. The expression
        is permuted to the gene order of ``gene_reference_path`` and transformed for the gene encoder on the CPU. The
        H&E tiles are transformed on the GPU in ``on_after_batch_transfer``.

        Args:
            train_collection (Path): Path of the spatialbatch collection (zarr) used for training.
            val_collection (Path): Path of the spatialbatch collection used for validation.
            test_collection (Path): Path of the spatialbatch collection used for testing.
            gene_reference_path (Path): h5ad whose ``var_names`` define the gene order the gene encoders expect.
            gene_enc_path (Path): Directory with the pretrained gene encoder files (one sub-directory per encoder).
            img_model_name (str): Name of the Image model to determine the transformation pipeline.
            gene_model_name (str): Name of the Gene model to determine the transformation for genes.
            image_key (str, optional): Name of the H&E image of the collections. Defaults to "he_image_aligned".
            batch_size (int, optional): Number of spots per batch and rank. Defaults to 64.
            chunk_size (int, optional): Number of consecutive spots read as one chunk. Defaults to 32.
            preload_nchunks (int, optional): Number of chunks fetched per request. Defaults to 128.
            num_workers (int, optional): Number of DataLoader workers. Defaults to 0 as the loader prefetches the
                next request in a thread itself. Several workers need a shuffled sampler, so the sequential
                validation and test loaders use at most one.
            pin_memory (bool, optional): Whether to pin the batches. Defaults to True.
            seed (int, optional): Seed of the training sampler. Defaults to 42.
            augment (bool, optional): Whether to apply data augmentation on the training set. Defaults to True.
            test_sampler (str, optional): How test batches are drawn. ``"sequential"``: runs of consecutive, i.e.
                spatially adjacent, spots of the rank's contiguous shard. ``"shuffled"``: random order within the
                shard (``preload_nchunks`` random chunks are pooled and shuffled per request, seeded by ``seed``).
                ``"interleaved"``: every ``world_size``-th spot of the slides in ``instance_id`` order, as the HF
                loader's ``DistributedSampler(shuffle=False)`` gave them. Defaults to "sequential".
        """
        super().__init__()
        self.collections = {"train": train_collection, "val": val_collection, "test": test_collection}
        self.gene_reference_path = Path(gene_reference_path)
        self.image_key = image_key
        self.batch_size = batch_size
        self.chunk_size = chunk_size
        self.preload_nchunks = preload_nchunks
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.seed = seed
        assert test_sampler in TEST_SAMPLERS, f"test_sampler must be one of {TEST_SAMPLERS}, got {test_sampler}"
        self.test_sampler = test_sampler

        self.img_transform = (
            TRANSFORMS[img_model_name] if img_model_name in TRANSFORMS.keys() else TRANSFORMS["default"]
        )
        self.img_transform_augment = (
            T.Compose([self.img_transform, TRANSFORMS["augment"]]) if augment else self.img_transform
        )
        self.gene_transform = build_gene_transform(gene_model_name, self.gene_reference_path, gene_enc_path)

        self.gene_names = ad.read_h5ad(self.gene_reference_path, backed="r").var_names
        self.rng = np.random.default_rng(seed)

    def setup(self, stage=None):
        """Opens the collections and maps the sample ids to integers."""
        zarr.config.set(
            {
                "codec_pipeline.path": "zarrs.ZarrsCodecPipeline",
                "threading.max_workers": max(
                    len(os.sched_getaffinity(0)) // (self.trainer.world_size * max(self.num_workers, 1)), 1
                ),
            }
        )
        self.groups = {split: zarr.open_group(str(path), mode="r") for split, path in self.collections.items()}

        # the genes of a collection are in the order of its first slide, which is not the order of the reference
        self.gene_idx = {}
        sample_ids = set()
        for split, group in self.groups.items():
            var_names = ad.io.read_elem(group[sorted(group.keys())[0]]["var"]).index
            idx = var_names.get_indexer(self.gene_names)
            assert (idx >= 0).all(), f"{split} collection misses genes of {self.gene_reference_path}"
            assert len(var_names) == len(self.gene_names), f"{split} collection has genes not in the reference"
            self.gene_idx[split] = torch.from_numpy(idx)
            for key in group.keys():
                sample_ids.update(ad.io.read_elem(group[key]["obs"])["sample_id"].unique())
        self.sample_to_id = {sample_id: i for i, sample_id in enumerate(sorted(sample_ids))}

    def _make_batch(self, batch: dict, split: str) -> dict:
        """
        Converts a spatialbatch batch to the batch the contrastive module reads.

        Args:
            batch (dict): Batch of the spatialbatch Loader, ``X`` is ``(batch, genes)`` sparse raw counts and the
                tiles ``(batch, 3, tile, tile)`` uint8.
            split (str): Split of the batch, which defines the gene order of ``X``.

        Returns
        -------
        dict
            ``image`` as ``(batch, 3, tile, tile)`` uint8, ``gexp`` as the output of the gene transform of
            ``(batch, 1, genes)`` and ``name`` as ``(batch,)`` int64.
        """
        gexp = batch["X"].to_dense()[:, self.gene_idx[split]].unsqueeze(1)
        name = batch["obs"]["sample_id"].map(self.sample_to_id).to_numpy(dtype=np.int64, copy=True)
        return {
            DatasetEnum.IMG: batch["images"][self.image_key],
            DatasetEnum.GEXP: self.gene_transform(gexp).contiguous(),
            DatasetEnum.NAME: torch.from_numpy(name),
        }

    def _instance_order(self, collection: SpatialDatasetCollection) -> np.ndarray:
        """Returns the loader rows of a collection sorted by slide, then by ``instance_id`` (the source order)."""
        instance_ids = [
            ad.io.read_elem(group["obs"])["instance_id"].astype(np.int64).to_numpy() for group in collection
        ]
        slide = np.concatenate([np.full(len(ids), i) for i, ids in enumerate(instance_ids)])
        return np.lexsort((np.concatenate(instance_ids), slide))

    def _create_dataloader(self, split: str, shuffle: bool, rng: np.random.Generator | None = None) -> DataLoader:
        """Creates the DataLoader of the shard of a split that belongs to this rank, shuffled with ``rng``."""
        collection = SpatialDatasetCollection(self.groups[split])
        sampler_args = {
            "chunk_size": self.chunk_size,
            "preload_nchunks": self.preload_nchunks,
            "batch_size": self.batch_size,
            "drop_last": True,
        }
        if split == "test" and self.test_sampler == "interleaved":
            sampler = InterleavedSampler(
                self._instance_order(collection),
                batch_size=self.batch_size,
                rank=self.trainer.global_rank,
                world_size=self.trainer.world_size,
                batches_per_request=max(self.chunk_size * self.preload_nchunks // self.batch_size, 1),
            )
        else:
            sampler = DistributedSampler(
                RandomSampler(**sampler_args, rng=rng) if shuffle else SequentialSampler(**sampler_args),
                dist_info=lambda: (self.trainer.global_rank, self.trainer.world_size),
            )
        loader = Loader(
            images=[self.image_key],
            return_annotations=["sample_id"],
            batch_sampler=sampler,
            to="torch",
            transform=partial(self._make_batch, split=split),
        ).use_collection(collection)
        num_workers = self.num_workers if shuffle else min(self.num_workers, 1)
        return DataLoader(
            loader,
            batch_size=None,
            num_workers=num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=num_workers > 0,
        )

    def train_dataloader(self):
        return self._create_dataloader("train", shuffle=True, rng=self.rng)

    def val_dataloader(self):
        return self._create_dataloader("val", shuffle=False)

    def test_dataloader(self):
        # a fresh generator, so every test pass sees the same batches
        shuffle = self.test_sampler == "shuffled"
        rng = np.random.default_rng(self.seed) if shuffle else None
        return self._create_dataloader("test", shuffle=shuffle, rng=rng)

    def on_after_batch_transfer(self, batch: dict, dataloader_idx: int) -> dict:
        """Transforms the tiles on the GPU, the augmentation only applies while training."""
        transform = self.img_transform_augment if self.trainer.training else self.img_transform
        batch[DatasetEnum.IMG] = transform(batch[DatasetEnum.IMG].float().div_(UINT8_MAX))
        return batch
