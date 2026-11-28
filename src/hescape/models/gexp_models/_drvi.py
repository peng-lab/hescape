import tempfile
from pathlib import Path

import anndata as ad
import torch
from drvi.utils import port_to_scvi_tools
from scvi.external import DRVI


def _build_drvi_model(path: str):
    return DRVIModel(path)


class DRVIModel(torch.nn.Module):
    def __init__(self, path: str | Path):
        """
        Loads the latent encoder of a pretrained DRVI model.

        drvi-py 0.3 dropped its own model for ``scvi.external.DRVI``, which cannot load checkpoints saved with
        drvi-py < 0.3. Those are ported to the scvi-tools format in a temporary directory first.

        Args:
            path (Path): Directory holding the DRVI model directory ``drvi`` and ``drvi_reference.h5ad``, an AnnData
                with the trained genes and covariate columns.
        """
        super().__init__()
        path = Path(path)
        adata = ad.read_h5ad(path / "drvi_reference.h5ad")
        init_params = torch.load(path / "drvi" / "model.pt", map_location="cpu", weights_only=False)["attr_dict"][
            "init_params_"
        ]
        # drvi-py < 0.3 checkpoints store the hidden sizes as ``encoder_dims``, scvi-tools as ``n_hidden``/``n_layers``
        if "encoder_dims" in init_params["non_kwargs"]:
            with tempfile.TemporaryDirectory() as tmp_dir:
                model_dir = port_to_scvi_tools(path / "drvi", Path(tmp_dir) / "drvi")
                self.trunk = DRVI.load(model_dir, adata=adata, accelerator="cpu").module.z_encoder
        else:
            self.trunk = DRVI.load(path / "drvi", adata=adata, accelerator="cpu").module.z_encoder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encodes the expression to the mean of the DRVI latent.

        Args:
            x (torch.Tensor): log1p counts as ``(batch, 1, genes)`` or ``(batch, genes)``.

        Returns
        -------
        torch.Tensor
            Latent mean as ``(batch, n_latent)``.
        """
        qz, _ = self.trunk(x.squeeze(1))
        return qz.loc
