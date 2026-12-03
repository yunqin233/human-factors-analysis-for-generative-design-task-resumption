import numpy as np

from .eeg_features import band_power, segment_psd


def _read_raw(path):
    import mne

    ext = path.lower().rsplit(".", 1)[-1]
    if ext == "edf":
        return mne.io.read_raw_edf(path, preload=True, verbose="error")
    if ext == "bdf":
        return mne.io.read_raw_bdf(path, preload=True, verbose="error")
    if ext == "vhdr":
        return mne.io.read_raw_brainvision(path, preload=True, verbose="error")
    if ext == "fif":
        return mne.io.read_raw_fif(path, preload=True, verbose="error")
    raise ValueError(f"不支持的 EEG 格式: {path}")


def _match_channels(raw, wanted):

    lookup = {c.lower(): c for c in raw.ch_names}
    rename, keep = {}, []
    for w in wanted:
        if w.lower() in lookup:
            orig = lookup[w.lower()]
            keep.append(orig)
            if orig != w:
                rename[orig] = w
    missing = [w for w in wanted if w.lower() not in lookup]
    raw.pick(keep)
    if rename:
        raw.rename_channels(rename)
    raw.reorder_channels([w for w in wanted if w not in missing])
    return missing


def detect_bad_channels(data_uv, z_thresh=5.0):

    logvar = np.log(np.var(data_uv, axis=1) + 1e-12)
    corr = np.corrcoef(data_uv)
    np.fill_diagonal(corr, np.nan)
    mean_r = np.nanmean(np.abs(corr), axis=1)

    def rz(v):
        med = np.median(v)
        mad = np.median(np.abs(v - med)) * 1.4826 + 1e-12
        return (v - med) / mad

    return np.where((np.abs(rz(logvar)) > z_thresh) | (rz(mean_r) < -z_thresh))[0]


def _blink_free_segments(data_uv, sfreq, frontal_idx, thresh=75.0, seg_s=2.0, pad_s=0.2):

    blink = np.any(np.abs(data_uv[frontal_idx]) > thresh, axis=0)
    pad = int(pad_s * sfreq)
    if blink.any():
        idx = np.where(blink)[0]
        mask = np.zeros_like(blink)
        for i in idx:
            mask[max(0, i - pad):i + pad + 1] = True
        blink = mask
    n = int(seg_s * sfreq)
    starts = [s for s in range(0, data_uv.shape[1] - n, n) if not blink[s:s + n].any()]
    return starts, n


def band_retention(before_uv, after_uv, sfreq, ch_idx, frontal_idx, bands, nperseg):
    starts, n = _blink_free_segments(before_uv, sfreq, frontal_idx)
    if not starts:
        return {b: float("nan") for b in bands}
    seg_b = np.concatenate([before_uv[ch_idx, s:s + n] for s in starts], axis=1)
    seg_a = np.concatenate([after_uv[ch_idx, s:s + n] for s in starts], axis=1)
    f, pb, _ = segment_psd(seg_b, sfreq, nperseg, 0.5)
    _, pa, _ = segment_psd(seg_a, sfreq, nperseg, 0.5)
    out = {}
    for name, (lo, hi) in bands.items():
        out[name] = float(np.median(band_power(f, pa, lo, hi) / band_power(f, pb, lo, hi)))
    return out


def preprocess_participant(cfg, pid, manual_bads=None):
    import mne
    from mne.preprocessing import ICA

    e = cfg["eeg"]
    raw = _read_raw(cfg.data_file("raw_eeg", pid=pid))
    missing = _match_channels(raw, e["channels"])
    raw.set_channel_types({c: "eeg" for c in raw.ch_names})
    raw.set_montage(e["montage"], on_missing="warn")
    if abs(raw.info["sfreq"] - e["sfreq"]) > 1e-6:
        raw.resample(e["sfreq"])
    sf = raw.info["sfreq"]


    if manual_bads:
        bads = [b for b in manual_bads if b in raw.ch_names]
    else:
        tmp = raw.copy().filter(1.0, 40.0, verbose="error").get_data() * 1e6
        bads = [raw.ch_names[i] for i in detect_bad_channels(tmp, e["auto_bad_z"])]

    def _prep(lo, hi):
        r = raw.copy()
        if e.get("notch"):
            r.notch_filter(e["notch"], verbose="error")
        r.filter(lo, min(hi, sf / 2 - 1), fir_design="firwin", verbose="error")
        r.info["bads"] = list(bads)
        if bads:
            r.interpolate_bads(reset_bads=True, verbose="error")
        r.set_eeg_reference("average", projection=False, verbose="error")
        return r

    raw_an = _prep(e["l_freq"], e["h_freq"])            
    raw_ica = _prep(e["ica_l_freq"], e["ica_h_freq"])   

    rank = len(raw.ch_names) - 1 - len(bads)            
    n_comp = e["ica_n_components"]
    if isinstance(n_comp, float) and n_comp < 1:
        n_comp_arg = n_comp
    else:
        n_comp_arg = int(min(n_comp, rank))
    ica = ICA(n_components=n_comp_arg, method="infomax", fit_params=dict(extended=True),
              random_state=cfg["seed"], max_iter="auto")
    ica.fit(raw_ica, verbose="error")

    probs, labels = _iclabel(raw_ica, ica)
    classes = ["brain", "muscle artifact", "eye blink", "heart beat", "line noise", "channel noise", "other"]
    exclude = []
    for k in range(ica.n_components_):
        for cls in e["iclabel_reject_classes"]:
            if probs is not None and probs[k, classes.index(cls)] > e["iclabel_threshold"]:
                exclude.append(k)
                break
            if probs is None and labels[k][0] == cls and labels[k][1] > e["iclabel_threshold"]:
                exclude.append(k)
                break
    before = raw_an.get_data() * 1e6
    raw_clean = ica.apply(raw_an.copy(), exclude=exclude, verbose="error")
    after = raw_clean.get_data() * 1e6

    ch = raw_clean.ch_names
    ret = band_retention(before, after, sf, [ch.index(c) for c in e["midline"] if c in ch],
                         [ch.index(c) for c in ("Fp1", "Fp2") if c in ch], e["bands"], e["welch_nperseg"])
    report = {"participant": pid, "missing_channels": missing, "bad_channels": bads,
              "n_interpolated": len(bads), "n_ica_components": int(ica.n_components_),
              "excluded_components": exclude, "n_excluded": len(exclude),
              "band_retention_median": ret}
    return after, sf, ch, report


def _iclabel(raw_ica, ica):

    try:
        from mne_icalabel.iclabel import iclabel_label_components

        probs = iclabel_label_components(raw_ica, ica, inplace=False)
        return np.asarray(probs), None
    except Exception:
        from mne_icalabel import label_components

        res = label_components(raw_ica, ica, method="iclabel")
        return None, list(zip(res["labels"], res["y_pred_proba"]))
