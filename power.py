import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def _fit(df, y, terms, slope):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = smf.mixedlm(f"{y} ~ {' + '.join(terms)}", df, groups="participant",
                        re_formula=f"~{slope}" if slope else "1")
        return m.fit(reml=True, method=["lbfgs"])


def simulate_power(d, y, terms, target, beta_grid, n_sims=1000, alpha=0.05, slope="WAIT", seed=0, n_jobs=1):
    base = _fit(d, y, terms, slope)
    fe = base.fe_params.copy()
    cov_re = base.cov_re.to_numpy()
    sigma = np.sqrt(base.scale)
    X = base.model.exog
    names = list(base.model.exog_names)
    Z_cols = ["Intercept"] + ([slope] if slope else [])
    pids = d["participant"].to_numpy()
    uniq = np.unique(pids)
    Z = np.column_stack([np.ones(len(d))] + ([d[slope].to_numpy(float)] if slope else []))
    ti = names.index(target)

    def one(beta, s):
        rng = np.random.default_rng(s)
        b = fe.to_numpy().copy()
        b[ti] = beta
        u = rng.multivariate_normal(np.zeros(len(Z_cols)), cov_re, size=len(uniq))
        umap = dict(zip(uniq, u))
        re = np.array([Z[i] @ umap[p] for i, p in enumerate(pids)])
        dd = d.copy()
        dd[y] = X @ b + re + rng.normal(0, sigma, len(d))
        try:
            r = _fit(dd, y, terms, slope)
            return float(r.pvalues[target]) < alpha
        except Exception:
            return False

    rows = []
    ss = np.random.SeedSequence(seed)
    for beta in beta_grid:
        seeds = ss.spawn(1)[0].generate_state(n_sims)
        if n_jobs > 1:
            from joblib import Parallel, delayed

            hits = Parallel(n_jobs=n_jobs)(delayed(one)(beta, int(s)) for s in seeds)
        else:
            hits = [one(beta, int(s)) for s in seeds]
        rows.append({"target": target, "outcome": y, "beta": beta, "power": float(np.mean(hits)), "n_sims": n_sims})
    return pd.DataFrame(rows)


def mde(power_table, target_power=0.80):

    t = power_table.sort_values("beta")
    above = t[t["power"] >= target_power]
    if above.empty:
        return np.nan
    i = t.index.get_loc(above.index[0])
    if i == 0:
        return float(above["beta"].iloc[0])
    b0, p0 = t["beta"].iloc[i - 1], t["power"].iloc[i - 1]
    b1, p1 = t["beta"].iloc[i], t["power"].iloc[i]
    return float(b0 + (target_power - p0) * (b1 - b0) / (p1 - p0))


def serial_power(powers):

    return float(np.prod(powers))
