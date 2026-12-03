import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats


def has_pymer4():
    try:
        import pymer4  

        return True
    except Exception:
        return False


def zscore(s):
    s = pd.to_numeric(s, errors="coerce")
    return (s - s.mean()) / s.std(ddof=0)


def person_center(df, col, group="participant"):

    m = df.groupby(group)[col].transform("mean")
    return df[col] - m, m - df[col].mean()


def prepare(df, scores, cfg):

    d = df.reset_index(drop=True).copy()
    s = scores.reset_index(drop=True)
    for c in s.columns:
        d[c] = zscore(s[c])
    d["IFACE"] = d["interface"].astype(int)          
    for cov in cfg["lmm"]["covariates"]:
        d[f"{cov}_z"] = zscore(d[cov])
    for m in cfg["pls"]["mediators"]:
        d[f"{m}_w"], d[f"{m}_b"] = person_center(d, m)
    d["scenario"] = d["scenario"].astype(str)
    d["participant"] = d["participant"].astype(str)
    return d


def fit(df, y, terms, cfg, slope="WAIT", scenario=True, reml=True, backend=None, groups_only=False):

    backend = backend or cfg["lmm"]["backend"]
    if backend == "auto":
        backend = "pymer4" if has_pymer4() else "statsmodels"
    rhs = " + ".join(terms) if terms else "1"
    if backend == "pymer4":
        from pymer4.models import Lmer

        re = f"(1 + {slope} | participant)" if slope else "(1 | participant)"
        if scenario:
            re += " + (1 | scenario)"
        m = Lmer(f"{y} ~ {rhs} + {re}", data=df)
        m.fit(REML=reml, summarize=False, verbose=False)
        c = m.coefs.reset_index().rename(columns={"index": "term", "Estimate": "estimate", "SE": "se", "DF": "df",
                                                  "T-stat": "stat", "P-val": "p", "2.5_ci": "ci_low",
                                                  "97.5_ci": "ci_high"})
        return c[["term", "estimate", "se", "df", "stat", "p", "ci_low", "ci_high"]], m
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if scenario and not groups_only:
            d = df.assign(_one=1)
            vc = {"pid": "0 + C(participant)", "scen": "0 + C(scenario)"}
            if slope:
                vc["pslope"] = f"0 + C(participant):{slope}"
            mod = smf.mixedlm(f"{y} ~ {rhs}", d, groups="_one", re_formula="0", vc_formula=vc)
        else:
            mod = smf.mixedlm(f"{y} ~ {rhs}", df, groups="participant", re_formula=f"~{slope}" if slope else "1")
        res = mod.fit(reml=reml, method=["lbfgs", "powell"])
    fe = res.fe_params.index
    ci = res.conf_int().loc[fe]
    c = pd.DataFrame({"term": fe, "estimate": res.fe_params.to_numpy(), "se": res.bse.loc[fe].to_numpy(),
                      "df": np.inf, "stat": res.tvalues.loc[fe].to_numpy(), "p": res.pvalues.loc[fe].to_numpy(),
                      "ci_low": ci[0].to_numpy(), "ci_high": ci[1].to_numpy()})
    return c, res


def coef(table, term):
    r = table[table["term"] == term]
    if r.empty:
        raise KeyError(term)
    return r.iloc[0]



def equation_terms(outcome, cfg, extra=()):

    p = cfg["pls"]
    terms = []
    for pred in p["paths"][outcome]:
        if pred in p["mediators"]:
            terms += [f"{pred}_w", f"{pred}_b"]
        else:
            terms.append(pred)
    terms += [f"{c}_z" for c in cfg["lmm"]["covariates"]] + list(extra)
    return terms


def direct_paths(d, cfg, backend=None):

    rows, fits = [], {}
    p = cfg["pls"]
    for out, preds in p["paths"].items():
        terms = equation_terms(out, cfg)
        tab, _ = fit(d, out, terms, cfg, backend=backend)
        fits[out] = tab
        for pred in preds:
            term = f"{pred}_w" if pred in p["mediators"] else pred
            r = coef(tab, term)
            rec = {"predictor": pred, "outcome": out, "term": term, **{k: r[k] for k in
                                                                      ("estimate", "se", "df", "p", "ci_low", "ci_high")}}
            if pred in p["mediators"]:
                rb = coef(tab, f"{pred}_b")
                rec.update({"between_estimate": rb["estimate"], "between_ci_low": rb["ci_low"],
                            "between_ci_high": rb["ci_high"]})
            rows.append(rec)
    return pd.DataFrame(rows), fits


def moderation(d, cfg, backend=None):
    inter = cfg["pls"]["interaction"]
    rows = []
    for out in inter["outcomes"]:
        extra = [x for x in (inter["predictor"], inter["moderator"]) if x not in cfg["pls"]["paths"][out]]
        terms = equation_terms(out, cfg, extra=extra) + [f"{inter['predictor']}:{inter['moderator']}"]
        tab, _ = fit(d, out, terms, cfg, backend=backend)
        r = coef(tab, f"{inter['predictor']}:{inter['moderator']}")
        rows.append({"outcome": out, **{k: r[k] for k in ("estimate", "se", "df", "p", "ci_low", "ci_high")}})
    return pd.DataFrame(rows)


def icc_table(df, cols):

    rows = []
    for c in cols:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = smf.mixedlm(f"{c} ~ 1", df.dropna(subset=[c]), groups="participant").fit(reml=True)
        tau = float(res.cov_re.iloc[0, 0])
        rows.append({"variable": c, "ICC": tau / (tau + res.scale)})
    return pd.DataFrame(rows)



def per_duration_interface(df, cfg, outcome="recovery_s"):

    from statsmodels.stats.multitest import multipletests

    d = df.copy()
    levels = [f"w{w}" for w in cfg["design"]["wait_levels_s"]]
    d["wait_cat"] = pd.Categorical(d["wait_cat"], categories=levels)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = smf.mixedlm(f"{outcome} ~ C(wait_cat) * interface + trial_position_z", d.assign(_one=1), groups="_one",
                          re_formula="0", vc_formula={"pid": "0 + C(participant)", "scen": "0 + C(scenario)"})
        res = mod.fit(reml=True, method=["lbfgs", "powell"])
    names = list(res.fe_params.index)
    V = res.cov_params().loc[names, names].to_numpy()
    beta = res.fe_params.to_numpy()
    inter_idx = [i for i, n in enumerate(names) if n.startswith("C(wait_cat)") and ":interface" in n]
    Lw = np.zeros((len(inter_idx), len(names)))
    for k, i in enumerate(inter_idx):
        Lw[k, i] = 1
    chi2 = float(Lw @ beta @ np.linalg.solve(Lw @ V @ Lw.T, Lw @ beta))
    F = chi2 / len(inter_idx)
    df2 = len(d) - len(names)
    rows = []
    for lev in levels:
        L = np.zeros(len(names))
        L[names.index("interface")] = -1
        nm = f"C(wait_cat)[T.{lev}]:interface"
        if nm in names:
            L[names.index(nm)] = -1
        est = float(L @ beta)
        se = float(np.sqrt(L @ V @ L))
        z = est / se
        rows.append({"wait": lev, "normal_minus_cue": est, "se": se, "ci_low": est - 1.96 * se,
                     "ci_high": est + 1.96 * se, "p_raw": float(2 * stats.norm.sf(abs(z)))})
    out = pd.DataFrame(rows)
    out["p_holm"] = multipletests(out["p_raw"], method="holm")[1]
    return out, {"F": F, "df1": len(inter_idx), "df2": df2, "p": float(stats.f.sf(F, len(inter_idx), df2))}



def linearity_lrt(d, outcome, cfg):

    cov = " + ".join(f"{c}_z" for c in cfg["lmm"]["covariates"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = dict(groups="participant", re_formula="~WAIT")
        lin = smf.mixedlm(f"{outcome} ~ WAIT * IFACE + {cov}", d, **base).fit(reml=False)
        cat = smf.mixedlm(f"{outcome} ~ C(wait_cat) * IFACE + {cov}", d, **base).fit(reml=False)
    lr = 2 * (cat.llf - lin.llf)
    dfd = len(cat.fe_params) - len(lin.fe_params)
    return {"outcome": outcome, "chi2": float(lr), "df": int(dfd), "p": float(stats.chi2.sf(lr, dfd))}



def heteroscedastic_refit(d, y, terms, cfg, by="wait_s"):

    tab, res = fit(d, y, terms, cfg, scenario=False, groups_only=True, backend="statsmodels")
    resid = pd.Series(np.asarray(res.resid), index=d.index)
    sd = resid.groupby(d[by]).std()
    w = d[by].map(sd)
    dd = d.copy()
    dd[y] = dd[y] / w
    dd["_inv_w"] = 1 / w
    for t in terms:
        if ":" not in t:
            dd[t] = dd[t] / w
    tab2, _ = fit(dd, y, ["_inv_w"] + terms, cfg, scenario=False, groups_only=True, backend="statsmodels")
    return tab2, sd



def tobit_right_censored(y, X, censor_at, clusters):

    from scipy.optimize import minimize

    y = np.asarray(y, float)
    X = np.column_stack([np.ones(len(y)), np.asarray(X, float)])
    cens = y >= censor_at

    def nll(theta, per=False):
        b, ls = theta[:-1], theta[-1]
        s = np.exp(ls)
        mu = X @ b
        ll = np.where(cens, stats.norm.logsf((censor_at - mu) / s), stats.norm.logpdf((y - mu) / s) - ls)
        return -ll if per else -ll.sum()

    b0 = np.linalg.lstsq(X, np.minimum(y, censor_at), rcond=None)[0]
    th0 = np.append(b0, np.log(np.std(y)))
    r = minimize(nll, th0, method="BFGS")
    eps = 1e-5
    G = np.zeros((len(y), len(r.x)))
    for k in range(len(r.x)):
        e = np.zeros(len(r.x))
        e[k] = eps
        G[:, k] = (nll(r.x + e, True) - nll(r.x - e, True)) / (2 * eps)
    H = np.linalg.inv(r.hess_inv) if np.ndim(r.hess_inv) else np.eye(len(r.x))
    Hinv = np.linalg.inv(H)
    meat = sum(np.outer(G[clusters == c].sum(0), G[clusters == c].sum(0)) for c in np.unique(clusters))
    V = Hinv @ meat @ Hinv
    return r.x[:-1], np.sqrt(np.diag(V))[:-1]
