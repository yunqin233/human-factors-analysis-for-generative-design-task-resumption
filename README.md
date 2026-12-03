# Human Factors Analysis of Task Resumption in Generative AI–Assisted Design

[简体中文](README.zh-CN.md)

This repository contains Python modules for examining how waiting duration and waiting interface relate to the way users resume a design task after receiving an AI-generated suggestion. The modules cover EEG, eye tracking, editing behavior, post-task ratings, and design quality scores.

## Scripts

| Scripts | Purpose |
| --- | --- |
| `eeg_preprocess.py`, `eeg_features.py` | Preprocess EEG signals and extract spectral features. |
| `eye.py` | Detect fixations, saccades and blinks, and measure the time to first revisit the original design object. |
| `behavior.py`, `trials.py` | Measure task resumption time, score ratings, and apply trial exclusion criteria. |
| `lmm.py`, `pls.py`, `mediation.py`, `power.py` | Fit mixed-effects and PLS-SEM models, estimate indirect effects, and assess statistical power. |
| `erp.py` | Extract event-related potential (ERP) epochs and compare amplitudes across conditions. |

## Inputs

Loading trials with `trials.py` requires an analysis configuration and the `io_utils.py` helper module.
