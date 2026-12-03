import numpy as np
import pandas as pd

from . import lmm


def monte_carlo_ci(coefs, n=20000, seed=0):

    rng = np.random.default_rng(seed)
    draws = np.prod([rng.normal(b, s, n) for b, s in coefs], axis=0)
    est = float(np.prod([b for b, _ in coefs]))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return est, float(lo), float(hi)


def chain_terms(chain, cfg):

    p = cfg["pls"]
    segs = []
    for a, b in zip(chain[:-1], chain[1:]):
        if a in p["mediators"]:
            term = f"{a}_b" if chain[0] in p["participant_level"] else f"{a}_w"
        else:
            term = a
        segs.append((b, term))
    return segs


def multilevel(d, fits, cfg, seed=0):
    rows = []
    for ch in cfg["pls"]["indirect"]:
        coefs = []
        for out, term in chain_terms(ch, cfg):
            r = lmm.coef(fits[out], term)
            coefs.append((float(r["estimate"]), float(r["se"])))
        est, lo, hi = monte_carlo_ci(coefs, cfg["lmm"]["n_monte_carlo"], seed)
        rows.append({"chain": " -> ".join(ch), "type": "2-1-1" if ch[0] in cfg["pls"]["participant_level"] else "1-1-1",
                     "estimate": est, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def _ols_coefs(df, y, xs):
    X = np.column_stack([np.ones(len(df))] + [df[x].to_numpy(float) for x in xs])
    b, *_ = np.linalg.lstsq(X, df[y].to_numpy(float), rcond=None)
    return dict(zip(xs, b[1:]))


def aggregated(cells, cfg, n_boot=5000, seed=0):

    p = cfg["pls"]

    def estimate(df):
        coefs = {}
        for out, preds in p["paths"].items():
            for k, v in _ols_coefs(df, out, preds).items():
                coefs[(k, out)] = v
        res = {}
        for ch in p["indirect"]:
            v = 1.0
            for a, b in zip(ch[:-1], ch[1:]):
                v *= coefs[(a, b)]
            res[" -> ".join(ch)] = v
        return res

    point = estimate(cells)
    groups = {k: v.to_numpy() for k, v in cells.groupby("participant").groups.items()}
    ids = np.array(list(groups))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(ids, size=len(ids), replace=True)
        boots.append(estimate(pd.concat([cells.loc[groups[i]] for i in pick], ignore_index=True)))
    B = pd.DataFrame(boots)
    return pd.DataFrame([{"chain": k, "estimate": v, "ci_low": np.percentile(B[k], 2.5),
                          "ci_high": np.percentile(B[k], 97.5)} for k, v in point.items()])


def parallel_competing(d, cfg, backend=None, seed=0):

    out_rows = []
    specs = [("RECOV", "WSUBJ", ["WAIT", "WSUBJ", "RSUBJ", "RECOV"]),
             ("FLOOK", "WCOG", ["WAIT", "WCOG", "RCOG", "FLOOK"])]
    for outcome, wait_med, chain in specs:
        terms = lmm.equation_terms(outcome, cfg, extra=[f"{wait_med}_w", f"{wait_med}_b"])
        tab, _ = lmm.fit(d, outcome, terms, cfg, backend=backend)
        r_direct = lmm.coef(tab, f"{wait_med}_w")

        coefs = []
        for out, term in chain_terms(chain, cfg)[:-1]:
            t2, _ = lmm.fit(d, out, lmm.equation_terms(out, cfg), cfg, backend=backend)
            r = lmm.coef(t2, term)
            coefs.append((float(r["estimate"]), float(r["se"])))
        last_term = chain_terms(chain, cfg)[-1][1]
        r = lmm.coef(tab, last_term)
        coefs.append((float(r["estimate"]), float(r["se"])))
        est, lo, hi = monte_carlo_ci(coefs, cfg["lmm"]["n_monte_carlo"], seed)
        out_rows.append({"outcome": outcome, "direct_from": f"{wait_med}_w", "direct_estimate": r_direct["estimate"],
                         "direct_ci_low": r_direct["ci_low"], "direct_ci_high": r_direct["ci_high"],
                         "serial_chain": " -> ".join(chain), "serial_estimate": est, "serial_ci_low": lo,
                         "serial_ci_high": hi})
    return pd.DataFrame(out_rows)
