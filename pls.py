import numpy as np
import pandas as pd


def _z(a):
    a = np.asarray(a, float)
    sd = a.std()
    return (a - a.mean()) / sd if sd > 0 else a * 0


def _ols(y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def _corr(a, b):

    sa, sb = np.std(a), np.std(b)
    if sa == 0 or sb == 0:
        return 0.0
    return float(np.mean((a - np.mean(a)) * (b - np.mean(b))) / (sa * sb))


class PLSSEM:
    def __init__(self, constructs, paths, max_iter=300, tol=1e-7):
        self.constructs = {k: dict(v) for k, v in constructs.items()}
        self.paths = {k: list(v) for k, v in paths.items()}
        self.names = list(self.constructs)
        self.max_iter, self.tol = max_iter, tol
        self.pred = {c: self.paths.get(c, []) for c in self.names}
        self.succ = {c: [o for o, ps in self.paths.items() if c in ps] for c in self.names}

    def with_modes(self, modes):
        c = {k: dict(v) for k, v in self.constructs.items()}
        for k, m in modes.items():
            c[k]["mode"] = m
        return PLSSEM(c, self.paths, self.max_iter, self.tol)


    def fit(self, df):
        n = len(df)
        X = {c: np.column_stack([_z(df[i]) for i in v["indicators"]]) for c, v in self.constructs.items()}
        w = {c: np.ones(X[c].shape[1]) for c in self.names}
        Y = {}

        def scores():
            for c in self.names:
                Y[c] = _z(X[c] @ w[c])

        scores()
        for it in range(self.max_iter):
            Z = {}
            for c in self.names:
                z = np.zeros(n)
                if self.pred[c]:
                    b = _ols(Y[c], np.column_stack([Y[p] for p in self.pred[c]]))
                    z += sum(bi * Y[p] for bi, p in zip(b, self.pred[c]))
                for s in self.succ[c]:
                    z += _corr(Y[c], Y[s]) * Y[s]
                Z[c] = _z(z) if np.any(z) else Y[c]
            delta = 0.0
            for c, v in self.constructs.items():
                if X[c].shape[1] == 1:
                    new = np.ones(1)
                elif v["mode"] == "B":
                    new = _ols(Z[c], X[c])
                else:
                    new = X[c].T @ Z[c] / n
                sd_new, sd_old = np.std(X[c] @ new), np.std(X[c] @ w[c])
                new = new / sd_new if sd_new > 0 else new
                old = w[c] / sd_old if sd_old > 0 else w[c]
                delta = max(delta, float(np.max(np.abs(new - old))))
                w[c] = new
            scores()
            if delta < self.tol:
                break

        for c in self.names:
            lam = np.array([_corr(X[c][:, k], Y[c]) for k in range(X[c].shape[1])])
            if lam.sum() < 0:
                w[c], Y[c] = -w[c], -Y[c]
        return PLSResult(self, X, w, Y, it + 1)


class PLSResult:
    def __init__(self, model, X, w, Y, n_iter):
        self.model, self.X, self.w, self.Y, self.n_iter = model, X, w, Y, n_iter
        self.scores = pd.DataFrame(Y)
        self.path_coefs, self.r2 = {}, {}
        for out, preds in model.paths.items():
            Xp = np.column_stack([Y[p] for p in preds])
            b = _ols(Y[out], Xp)
            for p, bi in zip(preds, b):
                self.path_coefs[(p, out)] = float(bi)
            resid = Y[out] - Xp @ b
            self.r2[out] = float(1 - resid.var() / Y[out].var())


    def loadings(self):
        rows = []
        for c, v in self.model.constructs.items():
            for k, ind in enumerate(v["indicators"]):
                rows.append({"construct": c, "indicator": ind,
                             "loading": _corr(self.X[c][:, k], self.Y[c]),
                             "weight": float(self.w[c][k])})
        return pd.DataFrame(rows)

    def reliability(self):

        L = self.loadings()
        rows = []
        for c, g in L.groupby("construct", sort=False):
            lam = g["loading"].to_numpy()
            if len(lam) < 2:
                continue
            rows.append({"construct": c, "n_indicators": len(lam), "CR": lam.sum() ** 2 / (lam.sum() ** 2 + (1 - lam ** 2).sum()),
                         "AVE": float(np.mean(lam ** 2)), "loadings": ", ".join(f"{x:.3f}" for x in np.sort(lam))})
        return pd.DataFrame(rows)

    def htmt(self):
        multi = [c for c, v in self.model.constructs.items() if len(v["indicators"]) >= 2]
        R = {}
        for i, a in enumerate(multi):
            for b in multi[i + 1:]:
                Xa, Xb = self.X[a], self.X[b]
                het = np.abs(np.corrcoef(Xa.T, Xb.T)[:Xa.shape[1], Xa.shape[1]:]).mean()

                def mono(M):
                    C = np.abs(np.corrcoef(M.T))
                    return C[np.triu_indices_from(C, 1)].mean()

                R[(a, b)] = float(het / np.sqrt(mono(Xa) * mono(Xb)))
        return pd.Series(R, name="HTMT")

    def vif(self):
        rows = []
        for out, preds in self.model.paths.items():
            for p in preds:
                others = [q for q in preds if q != p]
                if not others:
                    v = 1.0
                else:
                    Xo = np.column_stack([self.Y[q] for q in others] + [np.ones(len(self.Y[p]))])
                    resid = self.Y[p] - Xo @ _ols(self.Y[p], Xo)
                    v = 1.0 / max(1e-12, 1 - (1 - resid.var() / self.Y[p].var()))
                rows.append({"outcome": out, "predictor": p, "VIF": float(v)})
        return pd.DataFrame(rows)

    def indicator_vif(self, construct):
        X = self.X[construct]
        out = []
        for k in range(X.shape[1]):
            others = np.column_stack([np.delete(X, k, axis=1), np.ones(len(X))])
            resid = X[:, k] - others @ _ols(X[:, k], others)
            out.append(1.0 / max(1e-12, resid.var() / X[:, k].var()))
        return out


    def interaction(self, predictor, moderator, outcomes):

        prod = _z(self.Y[predictor] * self.Y[moderator])
        res = {}
        for out in outcomes:
            preds = list(dict.fromkeys(self.model.paths.get(out, []) + [predictor, moderator]))
            Xp = np.column_stack([self.Y[p] for p in preds] + [prod])
            res[out] = float(_ols(self.Y[out], Xp)[-1])
        return res

    def indirect(self, chains):
        out = {}
        for ch in chains:
            v = 1.0
            for a, b in zip(ch[:-1], ch[1:]):
                v *= self.path_coefs[(a, b)]
            out[" -> ".join(ch)] = v
        return out



def _one_boot(model, df, cluster, ids, groups, rng_seed, inter, chains):
    rng = np.random.default_rng(rng_seed)
    pick = rng.choice(ids, size=len(ids), replace=True)
    parts = [groups[i] for i in pick]
    d = pd.concat([df.loc[p] for p in parts], ignore_index=True)
    r = model.fit(d)
    est = {f"{a} -> {b}": v for (a, b), v in r.path_coefs.items()}
    if inter:
        est.update({f"{inter['predictor']} x {inter['moderator']} -> {o}": v
                    for o, v in r.interaction(inter["predictor"], inter["moderator"], inter["outcomes"]).items()})
    est.update({f"IND {k}": v for k, v in r.indirect(chains).items()})
    return est


def cluster_bootstrap(model, df, cluster="participant", n_boot=5000, seed=0, interaction=None, chains=(), n_jobs=1):

    df = df.reset_index(drop=True)
    groups = {k: v.to_numpy() for k, v in df.groupby(cluster).groups.items()}
    ids = np.array(list(groups))
    full = model.fit(df)
    point = {f"{a} -> {b}": v for (a, b), v in full.path_coefs.items()}
    if interaction:
        point.update({f"{interaction['predictor']} x {interaction['moderator']} -> {o}": v
                      for o, v in full.interaction(interaction["predictor"], interaction["moderator"],
                                                   interaction["outcomes"]).items()})
    point.update({f"IND {k}": v for k, v in full.indirect(chains).items()})
    seeds = np.random.SeedSequence(seed).generate_state(n_boot)
    if n_jobs and n_jobs > 1:
        from joblib import Parallel, delayed

        boots = Parallel(n_jobs=n_jobs)(delayed(_one_boot)(model, df, cluster, ids, groups, int(s), interaction, chains)
                                        for s in seeds)
    else:
        boots = [_one_boot(model, df, cluster, ids, groups, int(s), interaction, chains) for s in seeds]
    B = pd.DataFrame(boots)[list(point)]
    rows = []
    for k, v in point.items():
        b = B[k].to_numpy()
        lo, hi = np.percentile(b, [2.5, 97.5])
        p = min(1.0, 2 * min((np.sum(b <= 0) + 1) / (len(b) + 1), (np.sum(b >= 0) + 1) / (len(b) + 1)))
        se = b.std(ddof=1)
        rows.append({"effect": k, "estimate": v, "boot_se": se, "t": v / se if se > 0 else np.nan,
                     "ci_low": lo, "ci_high": hi, "p": p})
    return full, pd.DataFrame(rows), B
