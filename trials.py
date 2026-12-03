import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from . import io_utils as io
from .behavior import aggregate_quality, recovery_and_timeout, score_posttrial


def load_all(cfg):
    design = io.read_design(cfg)
    ev = io.read_events(cfg)
    edits = io.read_edits(cfg)
    pt = score_posttrial(io.read_posttrial(cfg), cfg["behavior"])
    parts = io.read_participants(cfg)
    quality = aggregate_quality(io.read_ratings(cfg), cfg["behavior"])
    beh = recovery_and_timeout(ev, edits, cfg["behavior"], cfg["design"]["timeout_s"])
    eye = pd.read_csv(cfg.deriv_file("eye_metrics.csv"))
    eeg = pd.read_csv(cfg.deriv_file("eeg_features.csv"))
    for d in (eye, eeg):
        d["participant"] = d["participant"].astype(str)
    df = design.merge(ev, on=["participant", "trial"], how="left")
    for d in (beh, eye, eeg, pt, quality):
        df = df.merge(d, on=["participant", "trial"], how="left")
    df = df.merge(parts, on="participant", how="left")
    return df


def add_design_variables(df, cfg):
    base = cfg["design"]["baseline_label"]
    df = df.copy()
    df["is_baseline"] = df["condition"].astype(str) == base
    df["wait_s"] = pd.to_numeric(df["wait_s"], errors="coerce")
    df["log_wait"] = np.log10(df["wait_s"])
    df["interface"] = (df["interface"].astype(str) == cfg["design"]["interface_levels"][1]).astype(int)
    levels = cfg["design"]["wait_levels_s"]
    df["wait_rank"] = df["wait_s"].map({w: i + 1 for i, w in enumerate(levels)})
    df["wait_cat"] = df["wait_s"].map(lambda w: f"w{int(w)}" if not np.isnan(w) else np.nan)
    df["trial_position"] = df["position"].astype(float)
    return df


def apply_exclusions(df, cfg, eye_max=None, eeg_max=None):

    eye_max = cfg["eye"]["max_loss_ratio"] if eye_max is None else eye_max
    eeg_max = cfg["eeg"]["max_artifact_ratio"] if eeg_max is None else eeg_max
    df = df.copy()
    ratios = list(cfg["eeg"]["ratios"])
    eeg_bad = ((df["w_art"] > eeg_max) | (df["r_art"] > eeg_max) |
               df[[f"w_{r}" for r in ratios] + [f"r_{r}" for r in ratios]].isna().any(axis=1))
    df["excl_timeout"] = df["timeout"].astype(bool)
    df["excl_eeg"] = ~df["excl_timeout"] & eeg_bad
    df["excl_eye"] = ~df["excl_timeout"] & ~df["excl_eeg"] & ((df["eye_loss"] > eye_max) | df["first_look_s"].isna())
    df["keep"] = ~(df["excl_timeout"] | df["excl_eeg"] | df["excl_eye"])
    return df


def retention_table(df):

    d = df[~df["is_baseline"]]
    g = d.groupby(["wait_s", "interface"])
    t = pd.DataFrame({"planned": g.size(), "timeout": g["excl_timeout"].sum(), "eeg": g["excl_eeg"].sum(),
                      "eye": g["excl_eye"].sum(), "kept": g["keep"].sum()}).reset_index()
    t["excluded_pct"] = 100 * (1 - t["kept"] / t["planned"])
    tot = t[["planned", "timeout", "eeg", "eye", "kept"]].sum()
    tot["excluded_pct"] = 100 * (1 - tot["kept"] / tot["planned"])
    tot["wait_s"], tot["interface"] = "total", ""
    return pd.concat([t, tot.to_frame().T], ignore_index=True)


def exclusion_test(df):

    d = df[~df["is_baseline"]].copy()
    d["excluded"] = (~d["keep"]).astype(int)
    d["cond"] = d["wait_s"].astype(int).astype(str) + "_" + d["interface"].astype(str)
    out = {}
    for name, f in (("condition", "excluded ~ C(cond)"), ("interface", "excluded ~ interface"),
                    ("wait", "excluded ~ C(wait_s)")):
        try:
            res = smf.gee(f, groups="participant", data=d, family=sm.families.Binomial(),
                          cov_struct=sm.cov_struct.Exchangeable()).fit()
            wt = res.wald_test_terms(skip_single=False, scalar=True).table
            row = wt.iloc[-1]
            out[name] = {"chi2": float(row["statistic"]), "df": int(row["df_constraint"]), "p": float(row["pvalue"])}
        except Exception as e:  
            out[name] = {"error": str(e)}
    return out


def aggregate_cells(df, cols):

    keys = ["participant", "wait_s", "interface"]
    agg = df.groupby(keys)[cols].mean().reset_index()
    first = df.groupby(keys)[["log_wait", "wait_rank", "wait_cat"]].first().reset_index()
    agg = agg.merge(first, on=keys)
    agg["scenario"] = "cell"
    agg["trial_position"] = df.groupby(keys)["trial_position"].mean().to_numpy()
    return agg
