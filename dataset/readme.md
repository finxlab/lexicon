# Dataset

Builds the Qlib Alpha158 datasets for S&P 500 and CSI 300.

```bash
python -c "from dataset.get_dataset import build_dataset; build_dataset('sp500', pred_horizon=5)"
python -c "from dataset.get_dataset import build_dataset; build_dataset('csi300', pred_horizon=5)"
```

Qlib data is read from `~/.qlib/qlib_data/us_data` and `~/.qlib/qlib_data/cn_data`.
The splits are written to `dataset/data/{US,CN}/{universe}_20_h5_dl2_{train,valid,test}.pkl`.

| | |
|---|---|
| Features | Alpha158, robust z-scored with statistics fit on the training period |
| Input window | 20 trading days |
| Target | `RET_5D` = close(t+5) / close(t+1) − 1, cross-sectionally rank-normalized in train/valid |
| Train / valid / test | 2009–2019 / 2020–2021 / 2022–2024 |

- `get_dataset.py`: builds and saves the splits
- `dataset.py`: data loader that yields one trading day per batch
- `2024_{sp500,csi300}.yaml`: Qlib handler settings and split dates
