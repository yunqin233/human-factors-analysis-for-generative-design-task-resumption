import numpy as np
import pandas as pd


def _runs(mask):

    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def detect_events(t, x, y, valid, sfreq, px_per_deg, vel_deg_s, min_fix_ms, blink_min_ms, blink_max_ms):

    valid = valid.astype(bool)
    dt = 1.0 / sfreq
    vx = np.gradient(np.where(valid, x, np.nan), dt)
    vy = np.gradient(np.where(valid, y, np.nan), dt)
    speed = np.hypot(vx, vy) / px_per_deg
    slow = valid & (speed < vel_deg_s)
    fix = []
    for a, b in _runs(slow):
        if (b - a) / sfreq * 1000 >= min_fix_ms:
            fix.append((t[a], t[b - 1], float(np.nanmean(x[a:b])), float(np.nanmean(y[a:b]))))
    fixations = pd.DataFrame(fix, columns=["start", "end", "x", "y"])
    fast = valid & (speed >= vel_deg_s)
    saccades = np.array([t[a] for a, b in _runs(fast)])
    blinks = []
    for a, b in _runs(~valid):
        dur = (b - a) / sfreq * 1000
        if blink_min_ms <= dur <= blink_max_ms:
            blinks.append(t[a])
    return fixations, saccades, np.array(blinks)


def _in_box(px, py, box):
    x0, y0, x1, y1 = box
    return (px >= x0) & (px <= x1) & (py >= y0) & (py <= y1)


def aoi_box(aoi, scenario, name):
    sub = aoi[(aoi["aoi"] == name) & (aoi["scenario"].astype(str).isin([str(scenario), "*"]))]
    if sub.empty:
        raise KeyError(f"情境 {scenario} 没有定义 AOI {name}")
    r = sub.iloc[0]
    return float(r["x0"]), float(r["y0"]), float(r["x1"]), float(r["y1"])


def participant_metrics(gaze, ev_p, design_p, aoi, c):

    t = gaze["time_s"].to_numpy()
    x, y = gaze["x"].to_numpy(float), gaze["y"].to_numpy(float)
    valid = gaze["valid"].to_numpy()
    fixations, saccades, blinks = detect_events(t, x, y, valid, c["sfreq"], c["px_per_deg"], c["ivt_velocity_deg_s"],
                                                c["min_fixation_ms"], c["blink_min_ms"], c["blink_max_ms"])
    scen = design_p.set_index("trial")["scenario"].to_dict()
    rows = []
    for _, r in ev_p.iterrows():
        tr, onset = r["trial"], r.get("suggestion_onset", np.nan)
        rec = {"participant": r["participant"], "trial": tr}
        k0, k1 = onset + c["key_window"][0], onset + c["key_window"][1]
        sel = (t >= k0) & (t < k1)
        rec["eye_loss"] = float(1 - valid[sel].mean()) if sel.any() else np.nan
        box = aoi_box(aoi, scen[tr], c["original_aoi"])
        cand = fixations[(fixations["end"] >= onset) & (fixations["start"] <= onset + c["first_look_max_s"])]
        inside = cand[_in_box(cand["x"], cand["y"], box)]
        rec["first_look_s"] = float(max(0.0, inside["start"].iloc[0] - onset)) if len(inside) else np.nan
        rec["first_look_abs"] = onset + rec["first_look_s"] if len(inside) else np.nan
        w0, w1 = r.get("request_click", np.nan), onset
        dur = w1 - w0
        if dur > 0:
            rec["blink_rate_wait"] = float(((blinks >= w0) & (blinks < w1)).sum() / dur * 60)
            rec["saccade_rate_wait"] = float(((saccades >= w0) & (saccades < w1)).sum() / dur)
        else:
            rec["blink_rate_wait"] = rec["saccade_rate_wait"] = np.nan
        rows.append(rec)
    return rows
