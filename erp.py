import numpy as np
import pandas as pd
from scipy import stats

CONDS = ["normal_short", "normal_long", "cue_short", "cue_long"]

EXPORT_NAMES = {"normal_long": "A", "cue_short": "B", "cue_long": "C", "normal_short": "short_normal"}


def condition_label(interface, wait_s, c):
    if wait_s in c["short_waits"]:
        g = "short"
    elif wait_s in c["long_waits"]:
        g = "long"
    else:
        return None
    return f"{'cue' if interface == 1 else 'normal'}_{g}"


def epochs(data, sfreq, ch_names, onsets, c):

    n0, n1 = int(round(c["tmin"] * sfreq)), int(round(c["tmax"] * sfreq))
    times = np.arange(n0, n1 + 1) / sfreq * 1000
    b0, b1 = [int(round(x * sfreq)) - n0 for x in c["baseline"]]
    rej = list(range(len(ch_names))) if c["reject_channels"] == "all" else [ch_names.index(x) for x in c["reject_channels"]]
    out = {}
    for tr, t in onsets.items():
        s = int(round(t * sfreq))
        if np.isnan(t) or s + n0 < 0 or s + n1 + 1 > data.shape[1]:
            out[tr] = None
            continue
        ep = data[:, s + n0:s + n1 + 1].copy()
        ep -= ep[:, b0:max(b1, b0 + 1)].mean(axis=1, keepdims=True)
        out[tr] = None if np.any(np.abs(ep[rej]) > c["reject_uv"]) else ep
    return times, out


def roi_wave(ep, ch_names, roi):
    return ep[[ch_names.index(x) for x in roi]].mean(axis=0)


def mean_amplitude(wave, times, win):
    sel = (times >= win[0]) & (times <= win[1])
    return float(wave[..., sel].mean(axis=-1)) if np.ndim(wave) == 1 else wave[..., sel].mean(axis=-1)


def condition_averages(ep_dict, meta, ch_names, c):

    by = {k: [] for k in CONDS}
    for _, r in meta.iterrows():
        lab = condition_label(int(r["interface"]), float(r["wait_s"]), c)
        ep = ep_dict.get(r["trial"])
        if lab and ep is not None:
            by[lab].append(ep)
    return {k: (np.mean(v, axis=0), len(v)) if v else (None, 0) for k, v in by.items()}


def contrast_test(x, label):

    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(n)
    t = m / se
    F = t ** 2
    tc = stats.t.ppf(0.975, n - 1)
    return {"effect": label, "estimate": m, "ci_low": m - tc * se, "ci_high": m + tc * se, "F": F, "df1": 1,
            "df2": n - 1, "p": float(2 * stats.t.sf(abs(t), n - 1)), "eta_p2": F / (F + n - 1), "n": n}


def rm_anova_2x2(cells):

    ns, nl, cs, cl = (cells[k] for k in CONDS)
    res = [contrast_test(((cs + cl) - (ns + nl)) / 2, "interface (cue − normal)"),
           contrast_test(((nl + cl) - (ns + cs)) / 2, "wait group (long − short)"),
           contrast_test((cl - cs) - (nl - ns), "interaction ((cue long − cue short) − (normal long − normal short))")]
    return pd.DataFrame(res)


def simple_effects(cells):
    from statsmodels.stats.multitest import multipletests

    ns, nl, cs, cl = (cells[k] for k in CONDS)
    rows = [contrast_test(cs - ns, "short: cue − normal"), contrast_test(cl - nl, "long: cue − normal"),
            contrast_test(nl - ns, "normal: long − short"), contrast_test(cl - cs, "cue: long − short")]
    t = pd.DataFrame(rows)
    t["p_holm"] = multipletests(t["p"], method="holm")[1]
    return t


def find_peak(wave, times, search, polarity):
    sel = np.where((times >= search[0]) & (times <= search[1]))[0]
    seg = wave[sel]
    i = int(np.argmax(seg) if polarity == "positive" else np.argmin(seg))
    return float(times[sel[i]])


def collapsed_localizer(per_part_avgs, times, ch_names, c):

    out = {}
    w0, w1 = c["window_ms"]
    half = c["localizer_width_ms"] / 2
    for comp, spec in c["localizer"].items():
        roi = c["rois"][comp]
        waves = {p: {k: roi_wave(v, ch_names, roi) for k, v in a.items()} for p, a in per_part_avgs.items()}
        collapsed = np.array([np.mean([w[k] for k in CONDS], axis=0) for w in waves.values()])
        peak = find_peak(collapsed.mean(axis=0), times, spec["search_ms"], spec["polarity"])
        lo, hi = peak - half, peak + half
        overlap = max(0.0, min(hi, w1) - max(lo, w0)) / (w1 - w0)
        loco = [find_peak(np.mean([np.mean([w[k] for k in CONDS if k != drop], axis=0) for w in waves.values()],
                                  axis=0), times, spec["search_ms"], spec["polarity"]) for drop in CONDS]

        n = len(collapsed)
        jk = np.array([find_peak(np.delete(collapsed, i, axis=0).mean(axis=0), times, spec["search_ms"],
                                 spec["polarity"]) for i in range(n)])
        se = np.sqrt((n - 1) / n * ((jk - jk.mean()) ** 2).sum())
        tc = stats.t.ppf(0.975, n - 1)
        out[comp] = {"peak_ms": peak, "window_ms": [lo, hi], "overlap_with_350_450": overlap,
                     "leave_one_condition_out_range_ms": [min(loco), max(loco)],
                     "jackknife_ci_ms": [peak - tc * se, peak + tc * se], "n_participants": n}
    return out


def grand_average_table(per_part_avgs, times, ch_names, c):

    cols = {"Time_ms": times}
    for comp in ("P3b", "N400"):
        roi = c["rois"][comp]
        for k in CONDS:
            w = np.mean([roi_wave(a[k], ch_names, roi) for a in per_part_avgs.values()], axis=0)
            if comp == "N400" and c.get("export_flip_n400", False):
                w = -w
            cols[f"{comp.lower()}_{EXPORT_NAMES[k]}"] = w
    t = pd.DataFrame(cols)
    order = ["Time_ms"] + [f"{p}_{s}" for p in ("p3b", "n400") for s in ("A", "B", "C", "short_normal")]
    return t[order]
