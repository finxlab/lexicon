"""Run-name builder for LEXICON runs."""
import re
from pathlib import Path


def _atlas_tag(cfg) -> str:
    """Pull a short tag from the semantic atlas artifact path."""
    p = Path(cfg.model.get("semantic_atlas_path", "dataset/embeddings/market_atlas_v0/atlas.pt"))
    parent = p.parent.name or "market_atlas"
    return parent.replace("market_atlas_", "ma_")


def build_run_name_suffix(cfg, include_seed: bool = True) -> str:
    m = cfg.model
    t = cfg.train
    loss = cfg.get("loss", {})
    universe = cfg.data.universe
    seed = t.get("seed", 42)

    d_h = str(m.get("d_h", "auto")).replace(" ", "")
    K = int(m.get("k_factors", 64))

    lam_pred = float(loss.get("lambda_pred", t.get("lam_pred", 1.0)))
    lam_sem = float(loss.get("lambda_sem", 0.0))
    lam_ground = float(loss.get("lambda_ground", 0.0))
    lam_res = float(loss.get("lambda_res", 0.0))
    lam_route = float(loss.get("lambda_route", 0.0))
    version_src = str(m.get("version", "") or m.get("name", "lexicon_stage2"))
    version_match = re.search(r"v\d+", version_src)
    # Fall back to the model-name tail (e.g. "stage2") so runs without an
    # explicit vNN version are not silently labelled with a stale one.
    fallback = version_src.rsplit("_", 1)[-1] or "stage2"
    version_tag = version_match.group(0) if version_match else fallback

    seed_tag = f"_s{seed}" if include_seed else ""

    run_tag = str(t.get("run_tag", "") or "").strip().replace(" ", "")
    run_tag = f"_{run_tag}" if run_tag and not run_tag.startswith("_") else (run_tag or "")

    return (
        f"{version_tag}_{universe}"
        f"_d{d_h}K{K}"
        f"_lp{lam_pred:g}_ls{lam_sem:g}_lg{lam_ground:g}_lres{lam_res:g}_lrt{lam_route:g}"
        f"{seed_tag}{run_tag}"
    )


def build_run_name(cfg, prefix: str, include_seed: bool = True) -> str:
    return f"{prefix}_{build_run_name_suffix(cfg, include_seed=include_seed)}"
