"""Bootstrap confidence intervals and paired-test pass on the pipeline CSVs.

What this script does
---------------------
Reads the per-session ablation CSVs and the per-session held-out
result CSV produced upstream, computes paired bootstrap 95%
confidence intervals on every cell of the (configuration × variant ×
protocol) ablation matrix, and runs paired bootstrap tests for a
fixed list of narrative contrasts (e.g. ``c0 vs c4 under LOSubO``,
``sentence_LM lift over pre_LM at c0``, ``held-out vs LOSubO``). A
Holm-Bonferroni multiple-comparison correction is applied across the
contrasts. Emits both a flat CSV and a Markdown table.

Why it exists
-------------
Reporting only point estimates leaves headline claims open to "that's
within noise" challenges. Bootstrap CIs and paired tests turn the
same point estimates into defensible statements with explicit
uncertainty bounds and corrected p-values, suitable for direct
embedding into the dissertation's results chapter.

How it fits in the pipeline
---------------------------
Standalone post-processor. Read-only on every upstream CSV. Writes
its own pair of outputs in the same folder so the dissertation
builder can quote the numbers directly.

Inputs (read from the same folder)
----------------------------------
``cb_ablation_per_subject.session.csv``
``cb_ablation_per_subject.subject.csv``
``cb_heldout_test_results.csv``

Outputs (written to the same folder)
------------------------------------
``cb_stats_bootstrap_ci.csv``    every cell with mean and 95% CI
``cb_stats_key_contrasts.md``    Markdown table of paired contrasts

Usage
-----
Click Run in PyCharm. Wall time ~30–60 s. No external dependencies
beyond numpy.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
# CSV inputs are siblings (Final CSVs/) or in a Final CSVs/ subfolder.
CSV_DIR = THIS_DIR if THIS_DIR.name == "Final CSVs" else (
    (THIS_DIR / "Final CSVs") if (THIS_DIR / "Final CSVs").is_dir() else THIS_DIR
)
PER_SESSION_CSV = {
    "session": CSV_DIR / "cb_ablation_per_subject.session.csv",
    "subject": CSV_DIR / "cb_ablation_per_subject.subject.csv",
}
HELDOUT_CSV = CSV_DIR / "cb_heldout_test_results.csv"
# Both bootstrap CSV and markdown contrasts table land in Final CSVs/
# alongside their source data and the dissertation. Self-contained zone.
OUT_BOOTSTRAP_CSV = CSV_DIR / "cb_stats_bootstrap_ci.csv"
OUT_CONTRASTS_MD = CSV_DIR / "cb_stats_key_contrasts.md"

CONFIGS = [
    "c0_minimal", "c1_dict", "c2_dict_combo", "c3_latency_align",
    "c4_artifact_reject", "c5_advanced_calib",
    "c6_experimental_decode", "c7_full_pipeline",
]
VARIANTS = ["pre_llm", "char_llm", "sentence_llm", "word_row"]
PROTOCOLS = ["session", "subject"]
N_BOOT = 10_000
SEED = 42
ALPHA = 0.05


def load_per_session_accs(csv_path: Path) -> Dict[Tuple[str, str], List[Tuple[str, float]]]:
    """Returns {(config, variant): [(session_name, accuracy), ...]}."""
    out: Dict[Tuple[str, str], List[Tuple[str, float]]] = defaultdict(list)
    with csv_path.open() as fh:
        for r in csv.DictReader(fh):
            out[(r["config"], r["variant"])].append(
                (r["session"], float(r["char_accuracy"]))
            )
    return out


def bootstrap_ci_mean(values: np.ndarray, *, n_boot: int = N_BOOT,
                      alpha: float = ALPHA, rng: np.random.Generator) -> Tuple[float, float, float]:
    """Returns (mean, lo, hi) where (lo, hi) is the (1-alpha) percentile CI."""
    n = values.size
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = values[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100 * alpha / 2))
    hi = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return (float(values.mean()), lo, hi)


def paired_bootstrap_diff(a: np.ndarray, b: np.ndarray, *,
                          n_boot: int = N_BOOT, alpha: float = ALPHA,
                          rng: np.random.Generator) -> Tuple[float, float, float, float]:
    """Returns (mean_diff, lo, hi, p_two_sided) for paired data a-b.

    p is the two-sided fraction of resamples whose mean diff has
    opposite sign to the observed mean diff (a non-parametric
    bootstrap analogue of a sign test).
    """
    if a.shape != b.shape:
        raise ValueError(f"paired_bootstrap_diff shape mismatch: {a.shape} vs {b.shape}")
    diffs = a - b
    n = diffs.size
    if n == 0:
        return (float("nan"), float("nan"), float("nan"), 1.0)
    obs = float(diffs.mean())
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100 * alpha / 2))
    hi = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    if obs == 0:
        p = 1.0
    elif obs > 0:
        p = float(2 * (boot_means <= 0).mean())
    else:
        p = float(2 * (boot_means >= 0).mean())
    p = float(min(max(p, 1.0 / n_boot), 1.0))
    return (obs, lo, hi, p)


def holm_bonferroni(p_values: List[float]) -> List[float]:
    """Holm-Bonferroni step-down correction. Returns adjusted p-values."""
    n = len(p_values)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: p_values[i])
    adj = [0.0] * n
    running_max = 0.0
    for rank, i in enumerate(order):
        adj_p = (n - rank) * p_values[i]
        if adj_p < running_max:
            adj_p = running_max
        else:
            running_max = adj_p
        adj[i] = float(min(adj_p, 1.0))
    return adj


def stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def main() -> None:
    rng = np.random.default_rng(SEED)

    # --- 1. Bootstrap CIs on every cell of the matrix --------------------
    rows_out: List[Dict[str, object]] = []
    for proto in PROTOCOLS:
        per_sess = load_per_session_accs(PER_SESSION_CSV[proto])
        for cfg in CONFIGS:
            for var in VARIANTS:
                key = (cfg, var)
                if key not in per_sess:
                    continue
                vals = np.asarray([v for _, v in per_sess[key]], dtype=float)
                m, lo, hi = bootstrap_ci_mean(vals, rng=rng)
                rows_out.append({
                    "protocol": proto,
                    "config": cfg,
                    "variant": var,
                    "n_sessions": int(vals.size),
                    "mean_acc": round(m, 4),
                    "ci_lo": round(lo, 4),
                    "ci_hi": round(hi, 4),
                    "ci_width": round(hi - lo, 4),
                })

    # Held-out test cell.
    held_rows = list(csv.DictReader(HELDOUT_CSV.open()))
    held_accs = np.asarray(
        [float(r["heldout_char_accuracy"]) for r in held_rows],
        dtype=float,
    )
    m, lo, hi = bootstrap_ci_mean(held_accs, rng=rng)
    rows_out.append({
        "protocol": "heldout",
        "config": "c0_minimal",
        "variant": "pre_llm",
        "n_sessions": int(held_accs.size),
        "mean_acc": round(m, 4),
        "ci_lo": round(lo, 4),
        "ci_hi": round(hi, 4),
        "ci_width": round(hi - lo, 4),
    })

    with OUT_BOOTSTRAP_CSV.open("w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
        wtr.writeheader()
        wtr.writerows(rows_out)
    print(f"[stats] wrote {OUT_BOOTSTRAP_CSV.name}: {len(rows_out)} cells with bootstrap CIs")

    # --- 2. Paired tests for key narrative claims ------------------------
    def paired(proto: str, cfg_a: str, var_a: str, cfg_b: str, var_b: str,
               label: str) -> Dict[str, object]:
        """Pair by session_name; both arms must have the same session set."""
        per_sess = load_per_session_accs(PER_SESSION_CSV[proto])
        rows_a = dict(per_sess[(cfg_a, var_a)])
        rows_b = dict(per_sess[(cfg_b, var_b)])
        common = sorted(set(rows_a) & set(rows_b))
        a = np.asarray([rows_a[s] for s in common], dtype=float)
        b = np.asarray([rows_b[s] for s in common], dtype=float)
        d, lo, hi, p = paired_bootstrap_diff(a, b, rng=rng)
        return {
            "label": label,
            "protocol": proto,
            "n_pairs": len(common),
            "mean_a": round(float(a.mean()), 4),
            "mean_b": round(float(b.mean()), 4),
            "mean_diff": round(d, 4),
            "ci_lo": round(lo, 4),
            "ci_hi": round(hi, 4),
            "p_raw": p,
        }

    # Held-out vs LOSubO contrast: per-subject paired (5 sessions per
    # subject -> mean per subject for held-out; LOSubO has 65 per-session
    # rows -> mean per subject; pair by subject).
    def held_vs_losubo() -> Dict[str, object]:
        held_by_subj: Dict[str, List[float]] = defaultdict(list)
        for r in held_rows:
            held_by_subj[r["subject_id"]].append(float(r["heldout_char_accuracy"]))
        losubo = load_per_session_accs(PER_SESSION_CSV["subject"])
        losubo_by_subj: Dict[str, List[float]] = defaultdict(list)
        for sess_name, acc in losubo[("c0_minimal", "pre_llm")]:
            # Subject id from session name like A_NN_SE001_CB_Train##.edf
            sid = "_".join(sess_name.split("_")[:2])
            losubo_by_subj[sid].append(acc)
        common = sorted(set(held_by_subj) & set(losubo_by_subj))
        a = np.asarray([np.mean(held_by_subj[s]) for s in common], dtype=float)
        b = np.asarray([np.mean(losubo_by_subj[s]) for s in common], dtype=float)
        d, lo, hi, p = paired_bootstrap_diff(a, b, rng=rng)
        return {
            "label": "Held-out test vs LOSubO c0 pre_LM (paired by subject)",
            "protocol": "heldout-vs-subject",
            "n_pairs": len(common),
            "mean_a": round(float(a.mean()), 4),
            "mean_b": round(float(b.mean()), 4),
            "mean_diff": round(d, 4),
            "ci_lo": round(lo, 4),
            "ci_hi": round(hi, 4),
            "p_raw": p,
        }

    contrasts = [
        # Headline: simpler-is-better thesis under both protocols.
        paired("session", "c0_minimal", "pre_llm", "c4_artifact_reject", "pre_llm",
               "c0 vs c4 pre_LM under LOSO"),
        paired("subject", "c0_minimal", "pre_llm", "c4_artifact_reject", "pre_llm",
               "c0 vs c4 pre_LM under strict LOSubO"),
        paired("session", "c0_minimal", "pre_llm", "c3_latency_align", "pre_llm",
               "c0 vs c3 pre_LM under LOSO"),
        paired("subject", "c0_minimal", "pre_llm", "c3_latency_align", "pre_llm",
               "c0 vs c3 pre_LM under strict LOSubO"),
        # Sentence_LM dominance.
        paired("session", "c0_minimal", "sentence_llm", "c0_minimal", "pre_llm",
               "sentence_LM beats pre_LM at c0 under LOSO"),
        paired("subject", "c0_minimal", "sentence_llm", "c0_minimal", "pre_llm",
               "sentence_LM beats pre_LM at c0 under strict LOSubO"),
        # Sentence_LM collapse at c2.
        paired("session", "c0_minimal", "sentence_llm", "c2_dict_combo", "sentence_llm",
               "sentence_LM c0 vs c2 (combo collapse, LOSO)"),
        paired("subject", "c0_minimal", "sentence_llm", "c2_dict_combo", "sentence_llm",
               "sentence_LM c0 vs c2 (combo collapse, LOSubO)"),
        # char_LM Bayesian rescoring negative result.
        paired("session", "c0_minimal", "char_llm", "c0_minimal", "pre_llm",
               "char_LM vs pre_LM at c0 under LOSO"),
        paired("subject", "c0_minimal", "char_llm", "c0_minimal", "pre_llm",
               "char_LM vs pre_LM at c0 under strict LOSubO"),
        # Held-out validation.
        held_vs_losubo(),
    ]

    p_raws = [c["p_raw"] for c in contrasts]
    p_adj = holm_bonferroni(p_raws)
    for c, pa in zip(contrasts, p_adj):
        c["p_holm"] = pa
        c["sig"] = stars(pa)

    # Markdown output.
    with OUT_CONTRASTS_MD.open("w") as fh:
        fh.write("# Statistical rigour pass — key contrasts\n\n")
        fh.write(
            f"Paired bootstrap with {N_BOOT:,} resamples, seed={SEED}. "
            f"Mean differences and 95% CIs are paired by session "
            f"(or by subject for the held-out contrast). p-values are "
            f"Holm-Bonferroni corrected over the {len(contrasts)} "
            f"contrasts in this table.\n\n"
        )
        fh.write("| # | Contrast | Protocol | n | mean A | mean B | Δ (A−B) | 95% CI | p (Holm) | sig |\n")
        fh.write("|---|----------|----------|---|--------|--------|---------|--------|----------|-----|\n")
        for i, c in enumerate(contrasts, start=1):
            fh.write(
                f"| {i} | {c['label']} | {c['protocol']} | {c['n_pairs']} | "
                f"{c['mean_a']:.4f} | {c['mean_b']:.4f} | "
                f"{c['mean_diff']:+.4f} | "
                f"[{c['ci_lo']:+.4f}, {c['ci_hi']:+.4f}] | "
                f"{c['p_holm']:.4f} | {c['sig']} |\n"
            )
        fh.write(
            "\n*Significance: \\*\\*\\* p < 0.001, \\*\\* p < 0.01, "
            "\\* p < 0.05, n.s. = not significant.*\n"
        )

    print(f"[stats] wrote {OUT_CONTRASTS_MD.name}: {len(contrasts)} key contrasts")
    print()
    print("Key results (mean diff, 95% CI, Holm-corrected p):")
    print("-" * 90)
    for c in contrasts:
        print(
            f"  {c['label']:55s} "
            f"Δ={c['mean_diff']:+.4f} "
            f"[{c['ci_lo']:+.4f}, {c['ci_hi']:+.4f}] "
            f"p={c['p_holm']:.4f} {c['sig']}"
        )


if __name__ == "__main__":
    main()
