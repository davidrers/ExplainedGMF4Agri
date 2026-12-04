Species with a map in both countries: barley, dry pulses, grassland, maize, oats, wheat.

### Own map against the other country's map

| species | maps alike (Spearman EE vs PT) | main AUC windows, Estonia | model's main window, Estonia | own - other map, Estonia fields | main AUC windows, Portugal | model's main window, Portugal | own - other map, Portugal fields | verdict |
|---|---|---|---|---|---|---|---|---|
| barley | +0.79 | Jun-Aug, Jul-Sep | Apr-Jun | +0.28 [+0.26, +0.31] (n 38) | Jun-Aug, Jul-Sep, Aug-Oct, Sep-Nov | May-Jul | -0.28 [-0.34, -0.22] (n 33) | partly |
| dry pulses | +0.33 | Mar-May, May-Jul | May-Jul | -0.16 [-0.25, -0.06] (n 35) | May-Jul, Jun-Aug | Apr-Jun | +0.03 [-0.26, +0.33] (n 17) | does not |
| grassland | +0.21 | Jun-Aug, Jul-Sep, Aug-Oct, Sep-Nov, Oct-Dec | May-Jul | -0.83 [-0.91, -0.75] (n 40) | Jun-Aug, Jul-Sep | Jul-Sep | +0.33 [+0.22, +0.43] (n 40) | partly |
| maize | +0.31 | Jul-Sep | Jul-Sep | -0.64 [-0.68, -0.60] (n 38) | Jul-Sep | Jun-Aug | +0.27 [+0.21, +0.33] (n 38) | partly |
| oats | +0.12 | May-Jul, Jun-Aug | Apr-Jun | -0.10 [-0.23, +0.03] (n 39) | Feb-Apr, Mar-May, Apr-Jun | Apr-Jun | -0.08 [-0.15, -0.01] (n 39) | does not |
| wheat | +0.41 | Apr-Jun, May-Jul | Jun-Aug | +0.60 [+0.51, +0.68] (n 37) | Mar-May | May-Jul | +0.02 [-0.11, +0.14] (n 40) | partly |

### The season's shift: centre month of the positive evidence

| species | NDVI peak | NDVI peak shift | AUC range | AUC centre | AUC shift (months) | Occlusion: EE → PT (shift) | SHAP: EE → PT (shift) | Drop: EE → PT (shift) |
|---|---|---|---|---|---|---|---|---|
| barley | EE Jun, PT Mar | -3 | EE 0.17, PT 0.18 | EE Jul/Aug, PT Jul/Aug | +0.0 | May/Jun → May/Jun (+0.1 [-0.3, +0.4]) | May → Jun (+1.1 [+0.9, +1.4]) | Jun/Jul → May/Jun (-0.7 [-1.1, -0.4]) |
| dry pulses | EE Jun, PT Feb | -4 | EE 0.17, PT 0.12 | EE May/Jun, PT Jul | +1.3 | Jun → May/Jun (-0.7 [-1.3, -0.1]) | Jun → Jun (+0.1 [-0.2, +0.5]) | Jun/Jul → May/Jun (-0.9 [-1.6, -0.2]) |
| grassland | EE Jun, PT Mar | -3 | EE 0.08, PT 0.09 | EE Jul/Aug, PT Jul/Aug | (+0.0, no clear peak) | Jun/Jul → Jul (+0.4 [+0.0, +0.7]) | Jun/Jul → Jul (+0.6 [+0.3, +0.9]) | Jun → May/Jun (-0.6 [-1.0, -0.1]) |
| maize | EE Aug, PT Aug | +0 | EE 0.24, PT 0.29 | EE Jun/Jul, PT Aug | +1.3 | Jul/Aug → Jul (-0.4 [-0.5, -0.2]) | Jul/Aug → Jul (-0.4 [-0.6, -0.3]) | Aug → Aug (-0.2 [-0.5, +0.0]) |
| oats | EE Jun, PT Mar | -3 | EE 0.15, PT 0.07 | EE Jun, PT May/Jun | (-0.1, no clear peak) | Jun → May/Jun (-0.6 [-0.9, -0.3]) | May/Jun → May/Jun (+0.2 [+0.1, +0.4]) | Jun/Jul → Jun (-0.5 [-0.9, -0.1]) |
| wheat | EE Jun, PT Mar | -3 | EE 0.20, PT 0.10 | EE Jun/Jul, PT Jun | (-0.6, no clear peak) | Jul → May/Jun (-1.4 [-1.9, -1.0]) | Jul/Aug → Jun (-1.2 [-1.5, -1.0]) | Jun/Jul → May/Jun (-1.0 [-1.3, -0.6]) |

### Own map against the other country's map, per method

| species | fields of | n | method | own | other | diff | lo | hi |
|---|---|---|---|---|---|---|---|---|
| barley | Estonia | 38 | Occlusion | +0.40 | +0.21 | +0.21 | +0.18 | +0.25 |
| barley | Estonia | 38 | SHAP | +0.19 | -0.12 | +0.30 | +0.27 | +0.32 |
| barley | Estonia | 38 | IG | +0.15 | -0.16 | +0.28 | +0.25 | +0.30 |
| barley | Estonia | 38 | Drop | +0.35 | +0.12 | +0.17 | +0.11 | +0.22 |
| barley | Portugal | 33 | Occlusion | -0.18 | +0.22 | -0.28 | -0.35 | -0.20 |
| barley | Portugal | 33 | SHAP | +0.13 | +0.52 | -0.31 | -0.36 | -0.26 |
| barley | Portugal | 33 | IG | -0.47 | -0.36 | -0.08 | -0.15 | -0.00 |
| barley | Portugal | 33 | Drop | +0.08 | +0.37 | -0.28 | -0.32 | -0.24 |
| dry pulses | Estonia | 35 | Occlusion | +0.45 | +0.85 | -0.30 | -0.42 | -0.17 |
| dry pulses | Estonia | 35 | SHAP | +0.65 | +0.70 | -0.02 | -0.09 | +0.04 |
| dry pulses | Estonia | 35 | IG | +0.59 | +0.76 | -0.19 | -0.29 | -0.09 |
| dry pulses | Estonia | 35 | Drop | +0.32 | +0.55 | -0.17 | -0.27 | -0.06 |
| dry pulses | Portugal | 17 | Occlusion | +0.05 | +0.39 | -0.02 | -0.29 | +0.25 |
| dry pulses | Portugal | 17 | SHAP | +0.75 | +0.61 | +0.10 | -0.14 | +0.34 |
| dry pulses | Portugal | 17 | IG | -0.04 | -0.35 | +0.01 | -0.23 | +0.26 |
| dry pulses | Portugal | 17 | Drop | -0.24 | +0.22 | -0.40 | -0.57 | -0.20 |
| grassland | Estonia | 40 | Occlusion | -0.34 | +0.55 | -0.80 | -0.88 | -0.71 |
| grassland | Estonia | 40 | SHAP | -0.35 | +0.70 | -0.87 | -0.95 | -0.78 |
| grassland | Estonia | 40 | IG | -0.33 | +0.42 | -0.60 | -0.71 | -0.49 |
| grassland | Estonia | 40 | Drop | -0.25 | +0.38 | -0.58 | -0.68 | -0.47 |
| grassland | Portugal | 40 | Occlusion | +0.84 | +0.02 | +0.76 | +0.68 | +0.83 |
| grassland | Portugal | 40 | SHAP | +0.76 | +0.43 | +0.31 | +0.19 | +0.43 |
| grassland | Portugal | 40 | IG | +0.18 | +0.62 | -0.30 | -0.46 | -0.12 |
| grassland | Portugal | 40 | Drop | +0.11 | -0.10 | +0.16 | +0.00 | +0.33 |
| maize | Estonia | 38 | Occlusion | +0.22 | +0.85 | -0.62 | -0.69 | -0.56 |
| maize | Estonia | 38 | SHAP | +0.33 | +0.90 | -0.58 | -0.62 | -0.53 |
| maize | Estonia | 38 | IG | +0.25 | +0.93 | -0.65 | -0.68 | -0.62 |
| maize | Estonia | 38 | Drop | +0.48 | +0.61 | -0.09 | -0.18 | +0.01 |
| maize | Portugal | 38 | Occlusion | +0.32 | +0.16 | +0.24 | +0.16 | +0.33 |
| maize | Portugal | 38 | SHAP | +0.72 | +0.38 | +0.30 | +0.25 | +0.34 |
| maize | Portugal | 38 | IG | +0.65 | +0.27 | +0.36 | +0.28 | +0.43 |
| maize | Portugal | 38 | Drop | +0.65 | +0.02 | +0.61 | +0.52 | +0.70 |
| oats | Estonia | 39 | Occlusion | +0.24 | +0.25 | -0.17 | -0.30 | -0.03 |
| oats | Estonia | 39 | SHAP | +0.35 | +0.43 | -0.11 | -0.23 | +0.00 |
| oats | Estonia | 39 | IG | +0.37 | +0.37 | -0.03 | -0.17 | +0.11 |
| oats | Estonia | 39 | Drop | +0.59 | +0.08 | +0.50 | +0.41 | +0.58 |
| oats | Portugal | 39 | Occlusion | +0.44 | +0.55 | -0.09 | -0.16 | -0.02 |
| oats | Portugal | 39 | SHAP | +0.39 | +0.68 | -0.26 | -0.32 | -0.19 |
| oats | Portugal | 39 | IG | +0.35 | -0.08 | +0.31 | +0.21 | +0.42 |
| oats | Portugal | 39 | Drop | +0.26 | +0.19 | +0.09 | -0.09 | +0.28 |
| wheat | Estonia | 37 | Occlusion | +0.59 | -0.09 | +0.52 | +0.40 | +0.63 |
| wheat | Estonia | 37 | SHAP | +0.60 | -0.19 | +0.62 | +0.54 | +0.70 |
| wheat | Estonia | 37 | IG | +0.75 | -0.03 | +0.59 | +0.51 | +0.67 |
| wheat | Estonia | 37 | Drop | +0.64 | +0.14 | +0.49 | +0.41 | +0.57 |
| wheat | Portugal | 40 | Occlusion | +0.28 | +0.25 | +0.04 | -0.07 | +0.14 |
| wheat | Portugal | 40 | SHAP | +0.41 | +0.71 | -0.26 | -0.34 | -0.18 |
| wheat | Portugal | 40 | IG | +0.08 | -0.27 | +0.21 | +0.07 | +0.33 |
| wheat | Portugal | 40 | Drop | +0.31 | +0.04 | +0.25 | +0.12 | +0.38 |
