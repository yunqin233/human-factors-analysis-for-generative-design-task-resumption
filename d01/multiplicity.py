import numpy as np
from statsmodels.stats.multitest import multipletests


def bh(p):
    p = np.asarray(p, float)
    return multipletests(p, method="fdr_bh")[1]


def holm(p):
    p = np.asarray(p, float)
    return multipletests(p, method="holm")[1]


def add_q(df, families, p_col="p"):

    df = df.copy()
    df["family"], df["q"] = "", np.nan
    for name, sel in families.items():
        m = sel(df)
        df.loc[m, "family"] = name
        df.loc[m, "q"] = bh(df.loc[m, p_col])
    return df
