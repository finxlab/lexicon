"""Optional Qlib dataset construction library."""
from __future__ import annotations

import os
import pickle
from pathlib import Path

import qlib
import yaml
from qlib.constant import REG_CN, REG_US
from qlib.contrib.data.handler import Alpha158
from qlib.data.dataset import DataHandlerLP, TSDatasetH

REPO = Path(__file__).resolve().parents[1]
UNIVERSE_CONFIG = {
    "csi300": ("CN", REG_CN, "~/.qlib/qlib_data/cn_data", "2024_csi300.yaml"),
    "csi500": ("CN", REG_CN, "~/.qlib/qlib_data/cn_data", "2024_csi500.yaml"),
    "sp500": ("US", REG_US, "~/.qlib/qlib_data/us_data", "2024_sp500.yaml"),
}


def build_dataset(universe: str, pred_horizon: int = 10) -> list[Path]:
    """Materialize train/valid/test Qlib datasets for one configured universe."""

    if universe not in UNIVERSE_CONFIG:
        raise ValueError(f"Invalid universe: {universe}")
    if pred_horizon <= 0:
        raise ValueError(f"pred_horizon must be positive, got {pred_horizon}")

    region_name, qlib_region, provider_uri, config_name = UNIVERSE_CONFIG[universe]
    qlib.init(provider_uri=os.path.expanduser(provider_uri), region=qlib_region)
    with (REPO / "dataset" / config_name).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    horizons = range(pred_horizon)
    label_expr = [f"Ref($close, -{h + 1}) / Ref($close, -1) - 1" for h in horizons]
    label_names = [f"RET_{h + 1}D" for h in horizons]
    config["data_handler_config"]["label"] = (label_expr, label_names)

    handler = Alpha158(**config["data_handler_config"])
    dataframe = handler.fetch(col_set="__all", data_key=DataHandlerLP.DK_L)
    dataframe_infer = handler.fetch(col_set="__all", data_key=DataHandlerLP.DK_I)
    print(f"dataframe shape: {dataframe.shape}, index names: {dataframe.index.names}")

    dataset_config = config["task"]["dataset"]["kwargs"]
    seq_len = dataset_config["step_len"]
    horizon_tag = f"h{pred_horizon}"
    out_dir = REPO / "dataset" / "data" / region_name
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs = [
        out_dir / f"{universe}_{seq_len}_{horizon_tag}_dataframe_learn.pkl",
        out_dir / f"{universe}_{seq_len}_{horizon_tag}_dataframe_infer.pkl",
    ]
    dataframe.to_pickle(outputs[0])
    dataframe_infer.to_pickle(outputs[1])

    dataset = TSDatasetH(
        handler=handler,
        segments=dataset_config["segments"],
        step_len=seq_len,
        fillna_type="ffill+bfill",
    )
    splits = {
        "train": dataset.prepare("train", col_set=["feature", "label"], data_key=DataHandlerLP.DK_L),
        "valid": dataset.prepare("valid", col_set=["feature", "label"], data_key=DataHandlerLP.DK_L),
        "test": dataset.prepare("test", col_set=["feature", "label"], data_key=DataHandlerLP.DK_I),
    }
    for name, split in splits.items():
        if hasattr(split, "get_index"):
            index = split.get_index()
            print(f"dl_{name}: len={len(index)}, names={index.names}, sample={index[:3]}")
        split.config(fillna_type="ffill+bfill")
        path = out_dir / f"{universe}_{seq_len}_{horizon_tag}_dl2_{name}.pkl"
        with path.open("wb") as handle:
            pickle.dump(split, handle)
        outputs.append(path)

    dataset_path = out_dir / f"{universe}_{seq_len}_{horizon_tag}_dl2_dataset.pkl"
    with dataset_path.open("wb") as handle:
        pickle.dump(dataset, handle)
    outputs.append(dataset_path)
    return outputs
