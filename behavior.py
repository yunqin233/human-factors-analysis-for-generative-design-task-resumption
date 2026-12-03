import numpy as np
import pandas as pd



def recovery_and_timeout(ev, edits, c, timeout_s):

    ed = edits.copy()
    if "is_effective" in ed.columns:
        ed = ed[ed["is_effective"].astype(bool)]
    else:
        ed = ed[ed["action"].isin(c["effective_actions"]) & (ed["target"] == c["effective_target"])]
    rows = []
    for _, r in ev.iterrows():
        onset = r.get("suggestion_onset", np.nan)
        sub = ed[(ed["participant"] == r["participant"]) & (ed["trial"] == r["trial"]) & (ed["time_s"] >= onset)]
        first = sub["time_s"].min() if len(sub) else np.nan
        submit = r.get("submit", np.nan)
        timeout = bool(np.isnan(submit) or (submit - onset) > timeout_s)
        rows.append({"participant": r["participant"], "trial": r["trial"],
                     "recovery_s": first - onset if not np.isnan(first) else np.nan,
                     "first_edit_abs": first, "timeout": timeout,
                     "submit_after_onset_s": submit - onset if not np.isnan(submit) else np.nan})
    return pd.DataFrame(rows)



def score_posttrial(pt, c):

    out = pt.copy()
    mx = c["scale_max"]
    for it in c["return_items_reverse"]:
        out[f"{it}_r"] = mx + 1 - out[it]
    out["wait_subj"] = out[c["wait_items"]].mean(axis=1)
    out["return_subj"] = out[[f"{it}_r" for it in c["return_items_reverse"]]].mean(axis=1)
    return out


def spearman_brown(a, b, groups=None):

    r = float(np.corrcoef(a, b)[0, 1])
    res = {"r": r, "spearman_brown": 2 * r / (1 + r)}
    if groups is not None:
        da = a - a.groupby(groups).transform("mean")
        db = b - b.groupby(groups).transform("mean")
        res["r_within"] = float(np.corrcoef(da, db)[0, 1])
    return res



def aggregate_quality(ratings, c):

    dims, prim, adj = c["quality_dims"], c["primary_raters"], c["adjudicator"]
    rows = []
    for (p, t), g in ratings.groupby(["participant", "trial"]):
        g = g.set_index("rater")
        rec = {"participant": p, "trial": t, "adjudicated": False}
        for d in dims:
            vals = g.loc[g.index.isin(prim), d].to_numpy(float)
            if vals.max() - vals.min() > c["max_range"] and adj in g.index:
                v4 = np.append(vals, float(g.loc[adj, d]))
                med = np.median(v4)
                drop = int(np.argmax(np.abs(v4 - med)))
                rec[f"q_{d}"] = float(np.delete(v4, drop).mean())
                rec["adjudicated"] = True
            else:
                rec[f"q_{d}"] = float(vals.mean())
        rec["quality"] = float(np.mean([rec[f"q_{d}"] for d in dims]))
        rows.append(rec)
    return pd.DataFrame(rows)


def icc2k(mat):

    mat = np.asarray(mat, float)
    mat = mat[~np.isnan(mat).any(axis=1)]
    n, k = mat.shape
    gm = mat.mean()
    ss_r = k * ((mat.mean(axis=1) - gm) ** 2).sum()
    ss_c = n * ((mat.mean(axis=0) - gm) ** 2).sum()
    ss_e = ((mat - gm) ** 2).sum() - ss_r - ss_c
    msr, msc, mse = ss_r / (n - 1), ss_c / (k - 1), ss_e / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (msc - mse) / n))


def krippendorff_alpha_interval(mat):

    mat = np.asarray(mat, float)
    units = [u[~np.isnan(u)] for u in mat]
    units = [u for u in units if len(u) >= 2]
    n_total = sum(len(u) for u in units)
    do = sum(((u[:, None] - u[None, :]) ** 2).sum() / (len(u) - 1) for u in units) / n_total
    allv = np.concatenate(units)
    de = ((allv[:, None] - allv[None, :]) ** 2).sum() / (n_total * (n_total - 1))
    return float(1 - do / de)


def rating_reliability(ratings, c):

    prim = ratings[ratings["rater"].isin(c["primary_raters"])]
    out = {}
    for d in c["quality_dims"] + ["overall"]:
        if d == "overall":
            wide = prim.assign(v=prim[c["quality_dims"]].mean(axis=1)).pivot_table(
                index=["participant", "trial"], columns="rater", values="v")
        else:
            wide = prim.pivot_table(index=["participant", "trial"], columns="rater", values=d)
        wide = wide[c["primary_raters"]]
        out[d] = {"krippendorff_alpha": krippendorff_alpha_interval(wide.to_numpy()),
                  "icc2k": icc2k(wide.to_numpy())}

    long = prim.melt(id_vars=["participant", "trial", "rater"], value_vars=c["quality_dims"])
    wide = long.pivot_table(index=["participant", "trial", "variable"], columns="rater", values="value")
    out["all_units_alpha"] = krippendorff_alpha_interval(wide[c["primary_raters"]].to_numpy())
    return out
