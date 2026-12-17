"""
LEXICON Stage 2 training

Usage:
    python main.py
    python main.py data.universe=sp500
"""

import json
import pickle
from pathlib import Path

import hydra
import pytorch_lightning as pl
import torch
import pandas as pd
from hydra.utils import instantiate, to_absolute_path
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import Callback, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

from dataset.dataset import init_data_loader
from src.trainer import LEXICONTrainer
from utils import get_root_dir, seed_everything
from utils.run_name import build_run_name

torch.set_float32_matmul_precision("high")


def _build_run_name(cfg: DictConfig, include_seed: bool = True) -> str:
    """Run name for one seed."""
    return build_run_name(cfg, prefix="lex", include_seed=include_seed)


def _build_run_group_name(cfg: DictConfig) -> str:
    """Run group name: the run name without the seed."""
    return _build_run_name(cfg, include_seed=False)


def _build_callbacks(cfg: DictConfig, run_name: str) -> list[Callback]:
    """Checkpoint and early-stopping callbacks."""
    checkpoint_dir = Path(get_root_dir()) / cfg.train.save_dir
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    early_cfg = cfg.train.get("early_stopping", {})
    early_monitor = early_cfg.get("monitor", "val_loss")
    early_min_delta = early_cfg.get("min_delta", 0.0)
    early_patience = early_cfg.get("patience", 10)
    early_verbose = early_cfg.get("verbose", True)
    early_mode = early_cfg.get("mode", "min")
    callbacks_cfg = [
        {
            "_target_": "pytorch_lightning.callbacks.LearningRateMonitor",
            "logging_interval": "step",
        },
        {
            "_target_": "pytorch_lightning.callbacks.ModelCheckpoint",
            "save_top_k": 1,
            "monitor": "val_loss",
            "mode": "min",
            "dirpath": str(checkpoint_dir),
            "filename": f"{run_name}" + "-bestvalloss-{epoch}-{val_loss:.4f}",
        },
    ]
    if bool(cfg.train.get("export_val_pred_checkpoint", False)):
        callbacks_cfg.append({
            "_target_": "pytorch_lightning.callbacks.ModelCheckpoint",
            "save_top_k": 1,
            "monitor": "val/pred",
            "mode": "min",
            "dirpath": str(checkpoint_dir),
            "filename": f"{run_name}" + "-bestvalpred-{epoch}",
        })
    if bool(cfg.train.get("export_val_ric_checkpoint", True)):
        callbacks_cfg.append({
            "_target_": "pytorch_lightning.callbacks.ModelCheckpoint",
            "save_top_k": 1,
            "monitor": "val/ric",
            "mode": "max",
            "dirpath": str(checkpoint_dir),
            "filename": f"{run_name}" + "-bestvalric-{epoch}",
        })
    callbacks_cfg.append(
        {
            "_target_": "pytorch_lightning.callbacks.EarlyStopping",
            "monitor": early_monitor,
            "min_delta": early_min_delta,
            "patience": early_patience,
            "verbose": early_verbose,
            "mode": early_mode,
        }
    )

    return [instantiate(cb_cfg) for cb_cfg in callbacks_cfg]


def _build_wandb_logger(cfg: DictConfig, run_name: str) -> WandbLogger:
    """W&B logger."""
    project = cfg.train.get("wandb_project", "LEXICON-new-sweep")
    logger_cfg = {
        "_target_": "pytorch_lightning.loggers.wandb.WandbLogger",
        "project": project,
        "name": run_name,
        "group": f"joint_{cfg.data.universe}",
        "entity": cfg.train.get("wandb_entity"),
        "save_dir": str(Path(get_root_dir()) / cfg.train.save_dir),
        "log_model": False,
        "reinit": True,
    }

    logger_cfg = {k: v for k, v in logger_cfg.items() if v is not None}
    return instantiate(logger_cfg)


def _save_eval_outputs(run_dir: Path, split: str, df: pd.DataFrame, metrics: dict) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    df.to_pickle(run_dir / f"{split}_pred_label.pkl")
    df.to_csv(run_dir / f"{split}_pred_label.csv")
    pd.DataFrame([metrics], index=["values"]).T.to_csv(run_dir / f"{split}_metrics.csv")


def _save_explanation_artifacts(run_dir: Path, split: str, module: LEXICONTrainer) -> None:
    factor_table = getattr(module, "_last_factor_name_table", None)
    if isinstance(factor_table, pd.DataFrame) and not factor_table.empty:
        factor_table.to_csv(run_dir / f"{split}_factor_names.csv", index=False)
    factor_signal = getattr(module, "_last_factor_signal_df", None)
    if isinstance(factor_signal, pd.DataFrame) and not factor_signal.empty:
        factor_signal.to_csv(run_dir / f"{split}_factor_signals.csv")
    factor_contrib = getattr(module, "_last_factor_contribution_summary", None)
    if isinstance(factor_contrib, pd.DataFrame) and not factor_contrib.empty:
        factor_contrib.to_csv(run_dir / f"{split}_factor_contribution_summary.csv", index=False)


def _get_universe_info(universe: str) -> tuple[str, str]:
    """Return (region_code, file_prefix) for a universe."""
    universe_map = {
        "csi300": ("CN", "csi300"),
        "sp500": ("US", "sp500"),
    }
    if universe not in universe_map:
        raise ValueError(f"Invalid universe: {universe}")
    return universe_map[universe]


def _prepare_dataset(cfg: DictConfig, region_code: str, universe_prefix: str):
    """Load the splits built by dataset/get_dataset.py."""
    data_path = Path(to_absolute_path(cfg.data.data_path))
    pred_horizon = cfg.data.pred_horizon
    window_size = cfg.data.window_size

    expected_files = {
        "train": data_path / region_code / f"{universe_prefix}_{window_size}_h{pred_horizon}_dl2_train.pkl",
        "valid": data_path / region_code / f"{universe_prefix}_{window_size}_h{pred_horizon}_dl2_valid.pkl",
        "test": data_path / region_code / f"{universe_prefix}_{window_size}_h{pred_horizon}_dl2_test.pkl",
    }

    missing = [str(p) for p in expected_files.values() if not p.exists()]
    if missing:
        missing_train = [str(expected_files["train"]), str(expected_files["valid"])]
        if any(p in missing for p in missing_train):
            raise FileNotFoundError(
                f"Missing dataset files: {', '.join(missing)}. See dataset/readme.md to build them."
            )

    print(f"========== Loading data from: {data_path} ==========")
    train_data = pickle.load(open(expected_files["train"], "rb"))
    valid_data = pickle.load(open(expected_files["valid"], "rb"))
    test_data = None
    load_test = bool(cfg.train.get("evaluate_test_after_fit", True)) or int(
        cfg.train.get("test_eval_interval", 0)
    ) > 0
    if load_test and expected_files["test"].exists():
        test_data = pickle.load(open(expected_files["test"], "rb"))
    elif not load_test:
        print("Test data is locked by config; not loading the test pickle.")
    else:
        print("Test pickle not found; skipping per-epoch test logging.")
    return train_data, valid_data, test_data


def _save_resolved_config(cfg: DictConfig, run_root: Path) -> Path:
    """Persist the exact resolved config beside every run's artifacts."""
    run_root.mkdir(parents=True, exist_ok=True)
    config_path = run_root / "config.yaml"
    config_path.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")
    return config_path


def train_joint(cfg: DictConfig, train_loader, valid_loader, test_loader, num_batches: int):
    """Train and return the best checkpoint path."""
    run_name = _build_run_name(cfg)
    run_group = _build_run_group_name(cfg)
    seed = cfg.train.get("seed", 42)
    region_code, _ = _get_universe_info(cfg.data.universe)
    run_root = Path(get_root_dir()) / "res" / region_code / run_group / f"seed_{seed}"
    config_path = _save_resolved_config(cfg, run_root)
    deterministic = bool(cfg.train.get("deterministic", True))
    use_wandb = bool(cfg.train.get("use_wandb", True))

    # T_max for scheduler
    T_max = num_batches * cfg.train.epochs
    module = LEXICONTrainer(cfg, T_max=T_max, test_loader=test_loader)

    # Logger & Callbacks
    wandb_logger = _build_wandb_logger(cfg, run_name) if use_wandb else None
    callbacks = _build_callbacks(cfg, run_name)

    trainer_kwargs = {
        "limit_train_batches": cfg.train.get("limit_train_batches", 1.0),
        "limit_val_batches": cfg.train.get("limit_val_batches", 1.0),
        "num_sanity_val_steps": int(cfg.train.get("num_sanity_val_steps", 2)),
    }
    trainer = pl.Trainer(
        logger=wandb_logger if use_wandb else True,  # True = default TensorBoard logger
        enable_checkpointing=True,
        callbacks=callbacks,
        max_epochs=cfg.train.epochs,
        accelerator="gpu" if cfg.train.device == "cuda" else "cpu",
        devices=cfg.train.gpu_counts,
        precision=cfg.train.precision,
        gradient_clip_val=cfg.train.gradient_clip_val,
        deterministic=deterministic,
        log_every_n_steps=50,
        **trainer_kwargs,
    )

    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=valid_loader)
    final_val_loss = trainer.callback_metrics.get("val_loss")
    if final_val_loss is None or not torch.isfinite(torch.as_tensor(final_val_loss)).all():
        raise RuntimeError(
            f"Training ended without a finite val_loss: {final_val_loss!r}. "
            "The run will not be marked complete."
        )

    loss_cfg = cfg.get("loss", {})
    pred_loss_mode = str(
        loss_cfg.get("pred_loss", cfg.train.get("pred_loss", "mse"))
    ).lower()
    final_val_pred = trainer.callback_metrics.get("val/pred")
    if pred_loss_mode == "normalized_mse" and (
        final_val_pred is None
        or not torch.isfinite(torch.as_tensor(final_val_pred)).all()
    ):
        raise RuntimeError(
            "Training ended without a finite val/pred for normalized_mse: "
            f"{final_val_pred!r}. The run will not be marked complete."
        )
    early_cfg = cfg.train.get("early_stopping", {})
    early_monitor = str(early_cfg.get("monitor", "val_loss"))
    final_early_metric = trainer.callback_metrics.get(early_monitor)
    if final_early_metric is None or not torch.isfinite(torch.as_tensor(final_early_metric)).all():
        raise RuntimeError(
            f"Training ended without a finite {early_monitor}: {final_early_metric!r}. "
            "The run will not be marked complete."
        )

    # Evaluate only the checkpoint families enabled by config.
    ckpt_callbacks = [cb for cb in trainer.callbacks if isinstance(cb, ModelCheckpoint)]
    ckpt_by_monitor = {cb.monitor: cb for cb in ckpt_callbacks}
    val_loss_ckpt = ckpt_by_monitor.get("val_loss")
    val_pred_ckpt = ckpt_by_monitor.get("val/pred")
    val_ric_ckpt = ckpt_by_monitor.get("val/ric")
    eval_specs = []
    if bool(cfg.train.get("export_val_pred_checkpoint", False)):
        eval_specs.append(("val_pred", val_pred_ckpt))
    if bool(cfg.train.get("export_val_ric_checkpoint", True)):
        eval_specs.append(("val_ric", val_ric_ckpt))
    if bool(cfg.train.get("export_val_loss_checkpoint", True)):
        eval_specs.append(("val_loss", val_loss_ckpt))
    meta = {
        "run_name": run_name,
        "run_group": run_group,
        "region": region_code,
        "seed": seed,
        "config_path": str(config_path),
        "fit_status": "completed",
        "final_val_loss": float(final_val_loss),
        "final_val_pred": float(final_val_pred) if final_val_pred is not None else None,
        "early_stop_monitor": early_monitor,
        "final_early_stop_metric": float(final_early_metric),
        "best_val_loss": float(val_loss_ckpt.best_model_score) if val_loss_ckpt and val_loss_ckpt.best_model_score is not None else None,
        "best_val_pred": float(val_pred_ckpt.best_model_score) if val_pred_ckpt and val_pred_ckpt.best_model_score is not None else None,
        "best_val_ric": float(val_ric_ckpt.best_model_score) if val_ric_ckpt and val_ric_ckpt.best_model_score is not None else None,
        "best_val_loss_ckpt": val_loss_ckpt.best_model_path if val_loss_ckpt else None,
        "best_val_pred_ckpt": val_pred_ckpt.best_model_path if val_pred_ckpt else None,
        "best_val_ric_ckpt": val_ric_ckpt.best_model_path if val_ric_ckpt else None,
    }

    save_final_artifacts = bool(cfg.train.get("save_final_artifacts", True))
    evaluate_test_after_fit = bool(cfg.train.get("evaluate_test_after_fit", True))
    if not save_final_artifacts:
        print("Skipping final checkpoint artifact export (train.save_final_artifacts=false).")
    else:
        device = torch.device("cuda" if cfg.train.device == "cuda" and torch.cuda.is_available() else "cpu")
        for tag, ckpt_cb in eval_specs:
            if ckpt_cb is None or not ckpt_cb.best_model_path:
                print(f"Best checkpoint not found for {tag}; skipping.")
                continue
            best_module = LEXICONTrainer.load_from_checkpoint(
                ckpt_cb.best_model_path,
                cfg=cfg,
                T_max=1,
                test_loader=test_loader,
            )
            best_module.to(device)
            run_dir = run_root / f"best_{tag}"
            valid_df, valid_metrics = best_module.run_inference_with_outputs(valid_loader)
            _save_eval_outputs(run_dir, "valid", valid_df, valid_metrics)
            _save_explanation_artifacts(run_dir, "valid", best_module)
            if not evaluate_test_after_fit:
                print(f"[{tag}] Test evaluation is locked (train.evaluate_test_after_fit=false).")
                continue
            if test_loader is None:
                print(f"[{tag}] Test loader not available; skipping final test evaluation.")
                continue
            test_df, test_metrics = best_module.run_inference_with_outputs(test_loader)
            _save_eval_outputs(run_dir, "test", test_df, test_metrics)
            _save_explanation_artifacts(run_dir, "test", best_module)
            print(
                f"[{tag}] Test metrics: "
                f"IC={test_metrics['ic']:.6f}, ICIR={test_metrics['icir']:.6f}, "
                f"RIC={test_metrics['ric']:.6f}, RICIR={test_metrics['ricir']:.6f}"
            )
            if use_wandb and wandb_logger is not None and hasattr(wandb_logger, "experiment"):
                wandb_logger.experiment.log({
                    f"test/ic_at_best_{tag}": test_metrics["ic"],
                    f"test/icir_at_best_{tag}": test_metrics["icir"],
                    f"test/ric_at_best_{tag}": test_metrics["ric"],
                    f"test/ricir_at_best_{tag}": test_metrics["ricir"],
                })

    run_root.mkdir(parents=True, exist_ok=True)
    (run_root / "meta.json").write_text(json.dumps(meta, indent=2))
    if use_wandb and wandb_logger is not None and hasattr(wandb_logger, "experiment"):
        wandb_logger.experiment.summary.update(meta)

    # Cleanup
    if use_wandb and wandb_logger is not None and hasattr(wandb_logger, "experiment"):
        wandb_logger.experiment.finish()

    if bool(cfg.train.get("export_val_pred_checkpoint", False)):
        return (
            meta.get("best_val_pred_ckpt")
            or meta.get("best_val_loss_ckpt")
            or meta.get("best_val_ric_ckpt")
        )
    return meta.get("best_val_ric_ckpt") or meta.get("best_val_loss_ckpt")


@hydra.main(version_base="1.3", config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    # Freeze the resolved config
    frozen_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    OmegaConf.set_readonly(frozen_cfg, True)

    # Seeding
    seed = frozen_cfg.train.get("seed", 42)
    seed_everything(seed)
    pl.seed_everything(seed, workers=True)
    deterministic = bool(frozen_cfg.train.get("deterministic", True))
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = bool(frozen_cfg.train.get("cudnn_benchmark", True))

    # Universe
    universe = frozen_cfg.data.universe
    region_code, universe_prefix = _get_universe_info(universe)
    print(f"Region: {region_code}, Universe: {universe}")

    # Data
    train_data, valid_data, test_data = _prepare_dataset(frozen_cfg, region_code, universe_prefix)

    # Data loaders
    num_workers = frozen_cfg.train.num_workers
    train_loader, num_batches = init_data_loader(train_data, shuffle=True, num_workers=num_workers)
    valid_loader, _ = init_data_loader(valid_data, shuffle=False, num_workers=num_workers)
    test_loader = None
    if test_data is not None:
        test_loader, _ = init_data_loader(test_data, shuffle=False, num_workers=num_workers)

    print(f"Train batches per epoch: {num_batches}")

    # Train
    best_ckpt = train_joint(frozen_cfg, train_loader, valid_loader, test_loader, num_batches)
    print(f"Best checkpoint: {best_ckpt}")


if __name__ == "__main__":
    main()
