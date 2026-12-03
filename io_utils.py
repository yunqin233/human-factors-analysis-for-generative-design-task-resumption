import json
import os

import numpy as np
import pandas as pd


def read_csv(path, **kw):
    return pd.read_csv(path, encoding="utf-8-sig", **kw)


def participants_list(cfg):
    df = read_csv(cfg.data_file("participants"))
    return sorted(df["participant"].astype(str).unique())


def read_design(cfg):
    df = read_csv(cfg.data_file("design"))
    df["participant"] = df["participant"].astype(str)
    return df


def read_events(cfg):
    ev = read_csv(cfg.data_file("events"))
    ev["participant"] = ev["participant"].astype(str)
    wide = ev.pivot_table(index=["participant", "trial"], columns="event", values="time_s", aggfunc="first")
    wide.columns.name = None
    return wide.reset_index()


def read_edits(cfg):
    df = read_csv(cfg.data_file("edits"))
    df["participant"] = df["participant"].astype(str)
    return df


def read_posttrial(cfg):
    df = read_csv(cfg.data_file("posttrial"))
    df["participant"] = df["participant"].astype(str)
    return df


def read_participants(cfg):
    df = read_csv(cfg.data_file("participants"))
    df["participant"] = df["participant"].astype(str)
    return df


def read_ratings(cfg):
    df = read_csv(cfg.data_file("ratings"))
    df["participant"] = df["participant"].astype(str)
    return df


def read_aoi(cfg):
    return read_csv(cfg.data_file("aoi"))


def read_gaze(cfg, pid):
    return read_csv(cfg.data_file("gaze", pid=pid))


def read_bad_channels(cfg):
    path = cfg.data_file("bad_channels")
    if not os.path.exists(path):
        return {}
    df = read_csv(path)
    out = {}
    for _, r in df.iterrows():
        chans = [c.strip() for c in str(r["channels"]).split(";") if c.strip() and c.strip().lower() != "nan"]
        out[str(r["participant"])] = chans
    return out


def save_clean_eeg(path, data_uv, sfreq, ch_names, info=None):
    np.savez_compressed(path, data=data_uv.astype(np.float32), sfreq=float(sfreq), ch_names=np.array(ch_names),
                        info=json.dumps(info or {}, ensure_ascii=False))


def load_clean_eeg(path):
    z = np.load(path, allow_pickle=False)
    data = z["data"].astype(np.float64)
    return data, float(z["sfreq"]), [str(c) for c in z["ch_names"]]


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
