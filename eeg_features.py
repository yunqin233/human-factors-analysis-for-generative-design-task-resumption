import numpy as np
from scipy.signal import periodogram


def artifact_mask(x, sfreq, thresh_uv, pad_s):

    bad = np.any(np.abs(x) > thresh_uv, axis=0)
    if not bad.any():
        return bad
    pad = int(round(pad_s * sfreq))
    if pad > 0:
        kernel = np.ones(2 * pad + 1)
        bad = np.convolve(bad.astype(float), kernel, mode="same") > 0
    return bad


def segment_psd(x, sfreq, nperseg, overlap, mask=None):

    n = x.shape[1]
    if n < nperseg:
        if mask is not None and mask.mean() > 0.5:
            return None, None, 0
        f, p = periodogram(x, fs=sfreq, window="hann", nfft=nperseg, detrend="constant", scaling="density", axis=-1)
        return f, p, 1
    step = max(1, int(round(nperseg * (1 - overlap))))
    starts = range(0, n - nperseg + 1, step)
    acc, used, f = None, 0, None
    for s in starts:
        if mask is not None and mask[s:s + nperseg].any():
            continue
        f, p = periodogram(x[:, s:s + nperseg], fs=sfreq, window="hann", nfft=nperseg, detrend="constant",
                           scaling="density", axis=-1)
        acc = p if acc is None else acc + p
        used += 1
    if used == 0:
        return None, None, 0
    return f, acc / used, used


def band_power(f, psd, lo, hi):
    sel = (f >= lo) & (f <= hi)
    return np.trapz(psd[..., sel], f[sel], axis=-1)


def ratio_values(f, psd, bands, ratios):

    bp = {b: band_power(f, psd, lo, hi) for b, (lo, hi) in bands.items()}
    return {name: float(np.mean(bp[num] / bp[den])) for name, (num, den) in ratios.items()}


def window_bounds(row, spec):

    e0, o0, e1, o1 = spec
    t0, t1 = row.get(e0, np.nan), row.get(e1, np.nan)
    if np.isnan(t0) or np.isnan(t1):
        return np.nan, np.nan
    return t0 + o0, t1 + o1


def window_features(data, sfreq, idx, t0, t1, e, analysis_idx=None):

    out = {"len_s": np.nan, "art": np.nan, "nseg": 0}
    out.update({r: np.nan for r in e["ratios"]})
    if np.isnan(t0) or np.isnan(t1) or t1 <= t0:
        return out
    s0, s1 = int(round(t0 * sfreq)), int(round(t1 * sfreq))
    s0, s1 = max(0, s0), min(data.shape[1], s1)
    if s1 - s0 < int(0.25 * sfreq):
        out["len_s"] = (s1 - s0) / sfreq
        return out
    seg = data[:, s0:s1]
    chk = seg if analysis_idx is None else seg[analysis_idx]
    mask = artifact_mask(chk, sfreq, e["amp_thresh_uv"], e["artifact_pad_s"])
    out["len_s"] = (s1 - s0) / sfreq
    out["art"] = float(mask.mean())
    f, p, used = segment_psd(seg[idx], sfreq, e["welch_nperseg"], e["welch_overlap"], mask)
    out["nseg"] = used
    if used:
        out.update(ratio_values(f, p, e["bands"], e["ratios"]))
    return out


def emg_power(data, sfreq, idx, t0, t1, e):

    if np.isnan(t0) or np.isnan(t1) or t1 - t0 < 1.0:
        return np.nan
    s0, s1 = int(round(t0 * sfreq)), int(round(t1 * sfreq))
    f, p, used = segment_psd(data[idx, s0:s1], sfreq, e["welch_nperseg"], e["welch_overlap"])
    if not used:
        return np.nan
    return float(np.log10(np.mean(band_power(f, p, 30, 45))))


def participant_features(data, sfreq, ch_names, ev, e, first_look=None):

    mid = [ch_names.index(c) for c in e["midline"]]
    tmp = [ch_names.index(c) for c in e["temporal_emg"] if c in ch_names]
    rows = []
    pooled = _pooled_baseline(data, sfreq, mid, ev, e)
    for _, r in ev.iterrows():
        row = r.to_dict()
        rec = {"participant": row["participant"], "trial": row["trial"]}
        phases = {}
        for ph, key in (("b", "baseline"), ("w", "wait"), ("r", "return")):
            t0, t1 = window_bounds(row, e["windows"][key])
            phases[ph] = window_features(data, sfreq, mid, t0, t1, e)
            for k, v in phases[ph].items():
                rec[f"{ph}_{k}"] = v
            if ph in ("w", "r"):
                rec[f"{ph}_emg"] = emg_power(data, sfreq, tmp, t0, t1, e) if tmp else np.nan

        for ph in ("w", "r"):
            for name in e["ratios"]:
                rw, rb = phases[ph][name], phases["b"][name]
                rec[f"{ph}_{name}"] = np.log10(rw) - np.log10(rb) if rw > 0 and rb > 0 else np.nan
                rec[f"{ph}nob_{name}"] = np.log10(rw) if rw > 0 else np.nan          
                pb = pooled.get(name, np.nan)
                rec[f"{ph}pool_{name}"] = np.log10(rw) - np.log10(pb) if rw > 0 and pb > 0 else np.nan

        tw0, tw1 = window_bounds(row, e["windows"]["wait"])
        last = e["sensitivity_last_s"]
        if not np.isnan(tw1) and tw1 - tw0 >= last:
            f4 = window_features(data, sfreq, mid, tw1 - last, tw1, e)
        else:
            f4 = window_features(data, sfreq, mid, tw0, tw1, e)
        for name in e["ratios"]:
            rw, rb = f4[name], phases["b"][name]
            rec[f"w4_{name}"] = np.log10(rw) - np.log10(rb) if rw > 0 and rb > 0 else np.nan

        if first_look is not None and row["trial"] in first_look:
            t0 = row["suggestion_onset"] + 0.5
            t1 = first_look[row["trial"]]
            if t1 - t0 >= 1.0:
                fr = window_features(data, sfreq, mid, t0, t1, e)
                for name in e["ratios"]:
                    rw, rb = fr[name], phases["b"][name]
                    rec[f"rfl_{name}"] = np.log10(rw) - np.log10(rb) if rw > 0 and rb > 0 else np.nan
        rows.append(rec)
    return rows


def _pooled_baseline(data, sfreq, idx, ev, e):

    pieces = []
    for _, r in ev.iterrows():
        t0, t1 = window_bounds(r.to_dict(), e["windows"]["baseline"])
        if np.isnan(t0) or t1 <= t0:
            continue
        s0, s1 = int(round(t0 * sfreq)), int(round(t1 * sfreq))
        seg = data[idx, s0:s1]
        if not artifact_mask(seg, sfreq, e["amp_thresh_uv"], 0).any():
            pieces.append(seg)
    if not pieces:
        return {}
    x = np.concatenate(pieces, axis=1)
    f, p, used = segment_psd(x, sfreq, e["welch_nperseg"], e["welch_overlap"])
    return ratio_values(f, p, e["bands"], e["ratios"]) if used else {}
