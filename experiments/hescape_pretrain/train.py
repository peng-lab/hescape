import json
import os
import subprocess
import warnings
from pathlib import Path

# os.environ["NCCL_P2P_LEVEL"] = "PIX"
import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

OmegaConf.register_new_resolver("eval", eval)
import faulthandler

from pytorch_lightning import seed_everything

faulthandler.enable()


def train(cfg: DictConfig) -> tuple[dict[str, float], bool]:
    """Fits and tests the model, returns the test metrics and whether this process is the global zero rank."""
    import pytorch_lightning as pl
    import torch
    from pytorch_lightning import Callback, LightningDataModule, LightningModule, Trainer
    from pytorch_lightning.loggers import Logger

    from hescape.modules.pretrain_module import ClampCallback

    torch.set_float32_matmul_precision("medium")
    from hescape._logging import logger as hescape_logger

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        hescape_logger.info(f"Available GPUs: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            hescape_logger.info(f"Device {i}: {torch.cuda.get_device_name(i)}")
    else:
        hescape_logger.info("No GPUs available.")

    if cfg.datamodule.get("seed"):
        pl.seed_everything(cfg.datamodule.seed, workers=True)

    hescape_logger.info("Instantiating datamodule...")
    dm: LightningDataModule = hydra.utils.instantiate(cfg.datamodule)

    hescape_logger.info("Instantiating model...")
    lr_lambda = hydra.utils.instantiate(cfg.model.cosine_scheduler)
    model: LightningModule = hydra.utils.instantiate(cfg.model.litmodule)
    model = model(lambda_scheduler=lr_lambda, cfg=cfg)

    hescape_logger.info("Instantiating callbacks and logger...")
    callbacks: list[Callback] = []
    for _, cb in cfg.training.callbacks.items():
        callbacks.append(hydra.utils.instantiate(cb))
    callbacks.append(ClampCallback())

    logger: list[Logger] = []
    for name, lg in cfg.training.logger.items():
        lgr = hydra.utils.instantiate(lg)

        logger.append(lgr)

    hescape_logger.info("Instantiating trainer...")
    trainer: Trainer = hydra.utils.instantiate(cfg.training.lightning.trainer)
    trainer = trainer(callbacks=callbacks, logger=logger)
    test_metrics = {}
    if cfg.training.train:
        hescape_logger.info("Training...")
        trainer.fit(model, datamodule=dm)

        hescape_logger.info("Testing...")
        test_metrics = trainer.test(model, datamodule=dm, verbose=True)[0]
    elif cfg.training.ckpt_path:
        hescape_logger.info(f"Testing {cfg.training.ckpt_path}...")
        # a checkpoint of this script, which also holds the run config, so not loadable with weights_only
        checkpoint = torch.load(cfg.training.ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        test_metrics = trainer.test(model, datamodule=dm, verbose=True)[0]
    return test_metrics, trainer.is_global_zero


def find_checkpoint(results_dir: Path, img_enc_name: str, gene_enc_name: str, seed: int) -> Path:
    """Returns the last checkpoint of the latest run in ``results_dir`` with the given encoders and seed."""
    runs = []
    for path in results_dir.glob("*/test_results.json"):
        run = json.loads(path.read_text())
        if (run["img_enc_name"], run["gene_enc_name"], run["seed"]) == (img_enc_name, gene_enc_name, seed):
            runs.append(path)
    assert runs, f"no run of {img_enc_name} + {gene_enc_name}, seed {seed} in {results_dir}"
    checkpoint = max(runs, key=lambda p: p.stat().st_mtime).parent / "checkpoints" / "last.ckpt"
    assert checkpoint.exists(), f"{checkpoint} is missing"
    return checkpoint


def find_project_root(path: str = ".") -> str:
    """Recursively finds the project root by looking for a '.git' directory."""
    # Start from the current working directory
    current_dir = Path(os.getcwd()).resolve()
    while current_dir != current_dir.parent:
        if (current_dir / ".git").is_dir():
            return str(current_dir)
        current_dir = current_dir.parent
    # If .git is not found, raise an error
    raise FileNotFoundError("Could not find project root with .git directory.")


# Register the custom resolver with OmegaConf
OmegaConf.register_new_resolver("project_root", find_project_root)


@hydra.main(config_path="./../configs", config_name="local_config", version_base="1.2")
def main(cfg: DictConfig) -> None:
    from rich.pretty import pprint

    sweep_params = HydraConfig.get().job.override_dirname

    img_enc_name = cfg.model.litmodule.img_enc_name
    gene_enc_name = cfg.model.litmodule.gene_enc_name
    img_proj = cfg.model.litmodule.img_proj
    img_finetune = cfg.model.litmodule.img_finetune
    gene_proj = cfg.model.litmodule.gene_proj  # Mostly fixed to linear
    gene_finetune = cfg.model.litmodule.gene_finetune

    seed = cfg.datamodule.seed
    # batch_size = cfg.datamodule.batch_size
    loss = cfg.model.litmodule.loss

    # set seed for reproducibility
    seed_everything(seed, workers=True)

    try:
        job_id = f"{HydraConfig.get().job.id}"  # _{HydraConfig.get().job.num}"
    except Exception:
        job_id = "local"
    if not cfg.training.train and cfg.training.ckpt_from:
        source = Path(cfg.paths.anatomy.output).parent / cfg.training.ckpt_from
        cfg.training.ckpt_path = str(find_checkpoint(source, img_enc_name, gene_enc_name, seed))

    wandb_name = f"{job_id}"  # -{img_enc_name}-{img_proj}-{gene_enc_name}-{gene_proj}-{seed}-{loss}"
    cfg.training.logger.wandb.name = wandb_name
    cfg.paths.anatomy.output = f"{cfg.paths.anatomy.output}/{wandb_name}"

    pprint(OmegaConf.to_container(cfg, resolve=True))
    test_metrics, is_global_zero = train(cfg)

    if test_metrics and is_global_zero:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        results = {
            "job_id": job_id,
            "git_commit": commit,
            "overrides": sweep_params,
            "img_enc_name": img_enc_name,
            "gene_enc_name": gene_enc_name,
            "seed": seed,
            "collection": OmegaConf.to_container(cfg.datamodule.collection, resolve=True)
            if "collection" in cfg.datamodule
            else None,
            "ckpt_path": cfg.training.ckpt_path,
            "test_shuffle": cfg.datamodule.get("test_shuffle", False),
            "test": test_metrics,
        }
        results_path = Path(cfg.paths.anatomy.output) / "test_results.json"
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_path.write_text(json.dumps(results, indent=2))
        print(f"test results: {results_path}")

    print(f"SWEEP PARAMS {sweep_params}, {cfg.paths.anatomy.output}")
    print(f"modelcheckpoint dirpath: {cfg.training.callbacks.model_checkpoint.dirpath}")
    print(f"csv logger name: {cfg.training.logger.csv.save_dir}")
    # print(f"encoder_path: {cfg.model.litmodule.encoder_path}")

    # os.makedirs(cfg.training.logger.wandb.save_dir, exist_ok=True)


if __name__ == "__main__":
    main()
