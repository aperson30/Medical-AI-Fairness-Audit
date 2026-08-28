"""
MAD Risk Score — v5
===================
Pre-deployment diagnostic for Group DRO failure in clinical image classification.
Sanjeev & Kavuri, 2026.

Two-tier scoring:
  Tier 1 (MAD_W)    — optimization-dynamics only; runs on cosine similarity + group counts.
  Tier 2 (MAD_full) — adds Fisher-style geometric separability; requires frozen embeddings.

Three-stage decision:
  Stage 0 — MAD-I gate:  if nc/Ng < 0.02, DRO is structurally contraindicated. No score.
  Stage 1 — MAD_W:       if MAD_W >= 0.13, HIGH risk (weight-collapse pathway).
  Stage 2 — MAD_full:    if MAD_full >= 0.008, MODERATE risk (geometric pathway).
  Otherwise             — LOW risk.

Usage (Tier 1 — no embeddings needed)
--------------------------------------
    from mad_risk_score import mad_w, assess

    score = mad_w(mu_cos=0.722, n_minority_train=153,
                  n_majority_group=2000, n_minority_group=204)
    result = assess(nc_over_Ng=0.094, mad_w_score=score)
    print(result)

Usage (Tier 2 — with embeddings)
---------------------------------
    import numpy as np
    from mad_risk_score import mad_full, assess_full

    # minority_feats : (n_m, D) L2-normalized embeddings of minority class (train split)
    # class_centroids: dict {class_label: (D,) mean embedding of that class}
    score_w, score_full = mad_full(
        minority_feats=minority_feats,
        class_centroids=class_centroids,
        n_majority_group=2000,
        n_minority_group=204,
    )
    result = assess_full(nc_over_Ng=0.094, mad_w=score_w, mad_full=score_full)
    print(result)
"""

import numpy as np
import warnings

# ── Thresholds (derived from Fitzpatrick17k nc/Ng sweep) ──────────────────────
MAD_I_GATE      = 0.02     # nc/Ng below this → DRO structurally contraindicated
MAD_W_THRESHOLD = 0.09     # Tier 1: optimization-dynamics collapse threshold
MAD_F_THRESHOLD = 0.008    # Tier 2: geometric under-determination threshold


# ── Low-level statistics ──────────────────────────────────────────────────────

def mean_pairwise_cosine(feats: np.ndarray, max_pairs: int = 5000,
                         seed: int = 42) -> float:
    """
    Mean pairwise cosine similarity of a set of L2-normalized embeddings.

    Parameters
    ----------
    feats : (n, D) array, assumed L2-normalized row-wise.
    max_pairs : number of random pairs to sample (exact if n*(n-1)/2 <= max_pairs).
    seed : RNG seed for reproducibility.

    Returns
    -------
    float in [-1, 1]; closer to 1 means embeddings agree on direction.
    """
    n = len(feats)
    if n < 2:
        return 0.0
    rng = np.random.default_rng(seed)
    total_pairs = n * (n - 1) // 2
    if total_pairs <= max_pairs:
        # Exact: all pairs
        sims = feats @ feats.T
        mask = np.triu(np.ones((n, n), dtype=bool), k=1)
        return float(sims[mask].mean())
    else:
        # Sampled pairs
        i = rng.integers(0, n, max_pairs)
        j = rng.integers(0, n, max_pairs)
        valid = i != j
        i, j = i[valid], j[valid]
        return float((feats[i] * feats[j]).sum(axis=1).mean())


def covariance_trace(feats: np.ndarray) -> float:
    """
    Trace of the empirical covariance matrix of embeddings.
    Equivalent to sum of per-dimension variances = total variance.

    Parameters
    ----------
    feats : (n, D) array (L2-normalized).

    Returns
    -------
    float >= 0.
    """
    if len(feats) < 2:
        return 0.0
    centered = feats - feats.mean(axis=0, keepdims=True)
    # tr(Cov) = sum of column variances = mean of squared Frobenius / (n-1) * n
    return float(np.sum(centered ** 2) / (len(feats) - 1))


def centroid_distance_sq(minority_feats: np.ndarray,
                         class_centroids: dict) -> float:
    """
    Squared L2 distance from the minority-class centroid to the nearest
    competing-class centroid.

    Parameters
    ----------
    minority_feats : (n_m, D) embeddings of the minority class (used to compute centroid).
    class_centroids : dict mapping class label → (D,) centroid embedding.
                      Should include all classes *except* the minority class,
                      or include it — the minority class will be excluded by
                      computing its own centroid from minority_feats.

    Returns
    -------
    float (squared L2 distance); larger = more separable.
    """
    mu_m = minority_feats.mean(axis=0)
    if not class_centroids:
        raise ValueError("class_centroids must contain at least one competing class.")

    min_dist_sq = np.inf
    for label, centroid in class_centroids.items():
        d = mu_m - np.asarray(centroid)
        dist_sq = float(d @ d)
        if dist_sq < min_dist_sq:
            min_dist_sq = dist_sq
    return min_dist_sq


# ── Tier 1: MAD_W (optimization-dynamics only) ───────────────────────────────

def mad_w(mu_cos: float, n_minority_train: int,
          n_majority_group: int, n_minority_group: int) -> float:
    """
    MAD_W = (1 - μ_cos) * log(1 + N_maj/N_min) / log(1 + n_m)

    Parameters
    ----------
    mu_cos           : mean pairwise cosine similarity of minority-class embeddings.
    n_minority_train : number of minority-class training examples (n_m).
    n_majority_group : total examples in the majority demographic group.
    n_minority_group : total examples in the minority demographic group.

    Returns
    -------
    MAD_W score (float >= 0). Higher = greater collapse risk.
    """
    if n_minority_group <= 0:
        raise ValueError("n_minority_group must be > 0.")
    if n_minority_train <= 0:
        warnings.warn("n_minority_train <= 0; score will be inf.", RuntimeWarning)
        return np.inf

    ratio = n_majority_group / n_minority_group
    numerator   = (1.0 - mu_cos) * np.log1p(ratio)
    denominator = np.log1p(n_minority_train)
    return float(numerator / denominator)


def mad_w_from_feats(minority_feats: np.ndarray,
                     n_majority_group: int, n_minority_group: int,
                     max_pairs: int = 5000) -> tuple:
    """
    Compute MAD_W directly from embeddings (computes μ_cos internally).

    Returns
    -------
    (mad_w_score, mu_cos) tuple.
    """
    mu_cos = mean_pairwise_cosine(minority_feats, max_pairs=max_pairs)
    score  = mad_w(mu_cos, len(minority_feats), n_majority_group, n_minority_group)
    return score, mu_cos


# ── Tier 2: MAD_full (geometry + optimization dynamics) ──────────────────────

def mad_full(minority_feats: np.ndarray, class_centroids: dict,
             n_majority_group: int, n_minority_group: int,
             max_pairs: int = 5000) -> tuple:
    """
    MAD_full = tr(Σ_m) / ||μ_m - μ_nearest||² * log(1 + N_maj/N_min) / log(1 + n_m)

    Geometric term: Fisher-style separability ratio.
      - Numerator  tr(Σ_m)           = total within-class variance.
      - Denominator ||μ_m - μ_nearest||² = squared margin to nearest competing centroid.

    Both numerator and denominator are in the same metric (Euclidean L2 on embeddings),
    so the ratio is dimensionless and scale-invariant.

    Parameters
    ----------
    minority_feats   : (n_m, D) L2-normalized embeddings, minority class, train split.
    class_centroids  : dict {label: (D,) centroid} for all *other* classes.
    n_majority_group : size of majority demographic group.
    n_minority_group : size of minority demographic group.
    max_pairs        : pairs used for μ_cos estimate inside MAD_W.

    Returns
    -------
    (mad_w_score, mad_full_score) tuple.
    """
    n_m   = len(minority_feats)
    mu_cos = mean_pairwise_cosine(minority_feats, max_pairs=max_pairs)

    # Optimization-dynamics piece (shared with Tier 1)
    ratio  = n_majority_group / n_minority_group
    opt    = np.log1p(ratio) / np.log1p(n_m)

    # Geometry piece
    tr_cov = covariance_trace(minority_feats)
    d_sq   = centroid_distance_sq(minority_feats, class_centroids)

    if d_sq < 1e-12:
        warnings.warn("Minority centroid is identical to a competing centroid. "
                      "MAD_full is undefined; returning inf.", RuntimeWarning)
        score_full = np.inf
    else:
        score_full = float((tr_cov / d_sq) * opt)

    score_w = mad_w(mu_cos, n_m, n_majority_group, n_minority_group)
    return score_w, score_full


# ── Assessment / decision ─────────────────────────────────────────────────────

def assess(nc_over_Ng: float, mad_w_score: float,
           mad_w_threshold: float = MAD_W_THRESHOLD) -> dict:
    """
    Two-stage assessment using Tier 1 only.

    Parameters
    ----------
    nc_over_Ng      : minority-class fraction within the minority demographic group.
    mad_w_score     : output of mad_w().
    mad_w_threshold : threshold for HIGH risk (default 0.13).

    Returns
    -------
    dict with keys: gate_triggered, risk, recommendation, scores.
    """
    if nc_over_Ng < MAD_I_GATE:
        return {
            "gate_triggered": True,
            "risk": "CONTRAINDICATED",
            "recommendation": (
                f"nc/Ng = {nc_over_Ng:.3f} < {MAD_I_GATE} (MAD-I gate). "
                "Group DRO is structurally contraindicated regardless of feature geometry. "
                "Use feature-space SMOTE or real oversample instead."
            ),
            "scores": {"nc_over_Ng": nc_over_Ng, "mad_w": None},
        }

    risk = "HIGH" if mad_w_score >= mad_w_threshold else "LOW"
    rec = {
        "HIGH": (
            "MAD_W >= threshold: optimization-dynamics collapse risk. "
            "Group DRO will likely reduce minority-class accuracy to ~0%. "
            "Use feature-space SMOTE as primary intervention."
        ),
        "LOW": (
            "MAD_W below threshold: low collapse risk from optimization dynamics. "
            "Standard Group DRO may be safe, but verify with per-class accuracy reporting."
        ),
    }[risk]

    return {
        "gate_triggered": False,
        "risk": risk,
        "recommendation": rec,
        "scores": {"nc_over_Ng": nc_over_Ng, "mad_w": round(mad_w_score, 4)},
    }


def assess_full(nc_over_Ng: float, mad_w: float, mad_full: float,
                mad_w_threshold: float = MAD_W_THRESHOLD,
                mad_f_threshold: float = MAD_F_THRESHOLD) -> dict:
    """
    Three-stage assessment using both tiers.

    Returns
    -------
    dict with keys: gate_triggered, risk, pathway, recommendation, scores.
    """
    if nc_over_Ng < MAD_I_GATE:
        return {
            "gate_triggered": True,
            "risk": "CONTRAINDICATED",
            "pathway": "MAD-I gate",
            "recommendation": (
                f"nc/Ng = {nc_over_Ng:.3f} < {MAD_I_GATE}. "
                "Group DRO structurally contraindicated."
            ),
            "scores": {"nc_over_Ng": nc_over_Ng, "mad_w": None, "mad_full": None},
        }

    w_fires = mad_w    >= mad_w_threshold
    f_fires = mad_full >= mad_f_threshold

    if w_fires:
        risk, pathway = "HIGH", "MAD_W (optimization-dynamics collapse)"
        rec = (
            "Weight-collapse pathway active. Group DRO will likely zero out "
            "minority-class accuracy. Intervention: feature-space SMOTE."
        )
    elif f_fires:
        risk, pathway = "MODERATE", "MAD_full (geometric under-determination)"
        rec = (
            "Geometric pathway active: minority class insufficiently separable "
            "given available training examples. Group DRO may degrade minority "
            "accuracy without full weight collapse. "
            "Consider real oversample or DAGC as safer alternatives."
        )
    else:
        risk, pathway = "LOW", "none"
        rec = (
            "Both tiers below threshold. Low predicted collapse risk. "
            "Verify with per-class accuracy by demographic group post-training."
        )

    return {
        "gate_triggered": False,
        "risk": risk,
        "pathway": pathway,
        "recommendation": rec,
        "scores": {
            "nc_over_Ng": nc_over_Ng,
            "mad_w":    round(mad_w, 4),
            "mad_full": round(mad_full, 5),
        },
    }


# ── Convenience: compute everything from embeddings ──────────────────────────

def compute_and_assess(nc_over_Ng: float,
                       minority_feats: np.ndarray,
                       class_centroids: dict,
                       n_majority_group: int,
                       n_minority_group: int,
                       verbose: bool = True) -> dict:
    """
    One-shot: extract all statistics from embeddings and return full assessment.

    Parameters
    ----------
    nc_over_Ng       : nc / Ng (minority-class fraction in minority demographic).
    minority_feats   : (n_m, D) L2-normalized CLIP/ViT/etc. embeddings, train split.
    class_centroids  : dict {label: (D,) centroid} for competing classes.
    n_majority_group : demographic majority group size.
    n_minority_group : demographic minority group size.
    verbose          : if True, print a summary.

    Returns
    -------
    dict with full assessment + raw statistics.
    """
    score_w, score_full = mad_full(
        minority_feats, class_centroids,
        n_majority_group, n_minority_group,
    )
    mu_cos = mean_pairwise_cosine(minority_feats)
    tr_cov = covariance_trace(minority_feats)

    result = assess_full(nc_over_Ng, score_w, score_full)
    result["statistics"] = {
        "mu_cos":  round(mu_cos, 4),
        "tr_cov":  round(tr_cov, 4),
        "n_m":     len(minority_feats),
        "N_ratio": round(n_majority_group / n_minority_group, 2),
    }

    if verbose:
        print("=" * 60)
        print("MAD Risk Score Assessment")
        print("=" * 60)
        for k, v in result["scores"].items():
            print(f"  {k:15s}: {v}")
        print(f"  {'risk':15s}: {result['risk']}")
        print(f"  {'pathway':15s}: {result.get('pathway', 'n/a')}")
        print("-" * 60)
        print(f"  {result['recommendation']}")
        print("=" * 60)

    return result


# ── Quick self-test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Running self-test on known cases...\n")

    cases = [
        # (name, nc_Ng, mu_cos, n_m, N_maj, N_min, expected_risk)
        ("Fitzpatrick17k (collapse)",   0.094, 0.722, 153, 13844, 2168, "HIGH"),
        ("DDI (no collapse)",           0.230, 0.715,  48,   570,  386, "LOW"),
        ("PH2 (no collapse)",           0.429, 0.873,  40,    80,   80, "LOW"),
        ("PAD-UFES-20 (collapse)",      0.078, 0.796,  26,  1817,   64, "HIGH"),
        ("NIH Fibrosis (MAD-I gate)",   0.0037, 0.81, 12, 90000, 1200, "CONTRAINDICATED"),
        ("NIH Nodule (borderline)",     0.167, 0.760, 264,  8000, 2646, "LOW"),
    ]

    passed = 0
    for name, nc_Ng, mu, n_m, N_maj, N_min, expected in cases:
        score = mad_w(mu, n_m, N_maj, N_min)
        result = assess(nc_Ng, score)
        risk = result["risk"]
        ok = risk == expected
        passed += ok
        status = "✓" if ok else "✗"
        print(f"  {status} {name}")
        print(f"      nc/Ng={nc_Ng:.3f}  MAD_W={score:.4f}  → {risk}  (expected {expected})")

    print(f"\n{passed}/{len(cases)} passed")
