# 📘 LEXICON: Making Factors Talk with Language-Grounded Anchors in Stock Return Prediction

Official code for the paper accepted at **KDD 2027**.

Namhyoung Kim, Jiwon Park, Yosep Na, and Jae Wook Song

## Overview

LEXICON is an interpretable factor model for cross-sectional stock-return prediction in which prediction and explanation share a single computation path. 
Atomic financial concepts are written as short natural-language propositions, each tied to a market state observable at prediction time, and embedded once by a frozen language model to form a fixed anchor dictionary.
A temporal–cross-sectional encoder grounds every stock in its observable anchor states, and an optimal-transport mechanism composes latent factors as
distributions over these anchors. The same composition defines each factor's financial meaning and builds its stock-specific loadings, so the model yields an exact factor- and anchor-level decomposition of the systematic component, with a bounded idiosyncratic term reported separately. 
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

## Usage

Training is a Hydra entry point; `configs/config.yaml` is the S&P 500 configuration.

```bash
python main.py                              # S&P 500
python main.py --config-name config_csi300  # CSI 300
```

Any field can be overridden from the command line:

```bash
python main.py data.universe=csi300 model.k_factors=512 loss.lambda_ground=0.05
```

## License

Released under the MIT License. See [LICENSE](LICENSE).

## 📚 Citation

```bibtex
@inproceedings{kim2027lexicon,
  author    = {Kim, Namhyoung and Park, Jiwon and Na, Yosep and Song, Jae Wook},
  title     = {{LEXICON}: Making Factors Talk with Language-Grounded Anchors in Stock Return Prediction},
  booktitle = {ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD 2027)},
  year      = {2027},
  note      = {To appear}
}
```
