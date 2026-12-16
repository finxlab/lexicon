# 📘 LEXICON: Making Factors Talk with Language-Grounded Anchors in Stock Return Prediction

Official code for the paper accepted at **KDD 2027**.
The extended version is available on [arXiv](https://arxiv.org/abs/2612.23417).

Namhyoung Kim, Jiwon Park, Yosep Na, and Jae Wook Song

## Overview

LEXICON is an interpretable factor model for cross-sectional stock-return prediction in which prediction and explanation share a single computation path.
Atomic financial concepts are written as short natural-language propositions, each tied to a market state observable at prediction time, and embedded once by a frozen language model to form a fixed anchor dictionary.
A temporal–cross-sectional encoder grounds every stock in its observable anchor states, and an optimal-transport mechanism composes latent factors as distributions over these anchors. The same composition defines each factor's financial meaning and builds its stock-specific loadings, so the model yields an exact factor- and anchor-level decomposition of the systematic component, with a bounded idiosyncratic term reported separately.
The explanation is therefore the forward computation itself, not a post-hoc attribution.

## Installation

```bash
# Python 3.11
pip install -r requirements.txt
```

`torch` is pinned to the version used in our environment; install the CUDA or CPU build
appropriate for your machine.

## Data

Market data is **not** included in this repository. Obtain it through
[Qlib](https://github.com/microsoft/qlib): we use Alpha158 features for the CSI 300 and
S&P 500 universes with a 20-day input window and a 5-day return horizon.

With the Qlib data under `~/.qlib/qlib_data/us_data` (S&P 500) and `~/.qlib/qlib_data/cn_data` (CSI 300),
build the train, validation, and test files from the repository root:

```bash
python -c "from dataset.get_dataset import build_dataset; build_dataset('sp500', pred_horizon=5)"
python -c "from dataset.get_dataset import build_dataset; build_dataset('csi300', pred_horizon=5)"
```

The files are written to `dataset/data/US` and `dataset/data/CN`.

## Usage

**1. Build the anchor dictionary.** The anchor embeddings are computed once per market and reused by every training run.

```bash
python pre_main.py                                                                         # S&P 500
python pre_main.py --config configs/stage1_rawfit_svd128_postcontrast_family_residual_v1_csi300.yaml  # CSI 300
```

**2. Train.** Training is a Hydra entry point; `configs/config.yaml` is the S&P 500 configuration.

```bash
python main.py                              # S&P 500
python main.py --config-name config_csi300  # CSI 300
```

Any field can be overridden from the command line, for example the random seed:

```bash
python main.py train.seed=2
python main.py --config-name config_csi300 train.seed=2
```

## License

Released under the MIT License. See [LICENSE](LICENSE).

## 📚 Citation

```bibtex
@inproceedings{kim2027lexicon,
  author    = {Kim, Namhyoung and Park, Jiwon and Na, Yosep and Song, Jae Wook},
  title     = {{LEXICON}: Making Factors Talk with Language-Grounded Anchors in Stock Return Prediction},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD 2027)},
  year      = {2027},
  note      = {To appear}
}

@misc{kim2026lexicon,
  author        = {Kim, Namhyoung and Park, Jiwon and Na, Yosep and Song, Jae Wook},
  title         = {{LEXICON}: Making Factors Talk with Language-Grounded Anchors in Stock Return Prediction},
  year          = {2026},
  eprint        = {2612.23417},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  note          = {Extended version}
}
```
