# AlphaEarth beside TESSERA and the raw bands

Parcel Macro-F1 over each zone's supported species, last state, 3 draws; loss = 1 - score / the target zone's own model's.

## Means, and AlphaEarth paired with each arm on the same model, draw and test zone

| model | k | TESSERA v2 | Raw bands | AlphaEarth | AlphaEarth ahead of TESSERA v2 | AlphaEarth ahead of Raw bands |
|---|---|---|---|---|---|---|
| zone's own model | 10 | 0.406 | 0.317 | 0.292 | 0 of 27 | 7 of 27 |
| zone's own model | 50 | 0.460 | 0.391 | 0.349 | 0 of 27 | 2 of 27 |
| zone's own model | 250 | 0.512 | 0.470 | 0.397 | 0 of 27 | 0 of 27 |
| EU model | 10 | 0.380 | 0.259 | 0.249 | 0 of 27 | 11 of 27 |
| EU model | 50 | 0.407 | 0.313 | 0.298 | 0 of 27 | 7 of 27 |
| EU model | 250 | 0.460 | 0.393 | 0.350 | 1 of 27 | 2 of 27 |
| foreign, within group | 10 | 0.347 | 0.247 | 0.241 | 3 of 78 | 30 of 78 |
| foreign, within group | 50 | 0.408 | 0.313 | 0.280 | 2 of 78 | 14 of 78 |
| foreign, within group | 250 | 0.440 | 0.372 | 0.316 | 2 of 78 | 9 of 78 |
| foreign, between groups | 10 | 0.287 | 0.184 | 0.178 | 8 of 138 | 60 of 138 |
| foreign, between groups | 50 | 0.342 | 0.230 | 0.213 | 8 of 138 | 54 of 138 |
| foreign, between groups | 250 | 0.380 | 0.275 | 0.220 | 2 of 138 | 28 of 138 |

## Per zone, own model: TESSERA / raw bands / AlphaEarth

| zone | k = 10 | k = 50 | k = 250 |
|---|---|---|---|
| 11 | 0.300 / 0.234 / 0.241 | 0.327 / 0.298 / 0.262 | 0.375 / 0.374 / 0.317 |
| 12 | 0.325 / 0.238 / 0.202 | 0.352 / 0.304 / 0.279 | 0.383 / 0.356 / 0.316 |
| 13 | 0.497 / 0.386 / 0.331 | 0.560 / 0.453 / 0.390 | 0.634 / 0.574 / 0.456 |
| 14 | 0.320 / 0.271 / 0.213 | 0.405 / 0.321 / 0.268 | 0.457 / 0.394 / 0.312 |
| 15 | 0.428 / 0.315 / 0.284 | 0.477 / 0.375 / 0.343 | 0.528 / 0.481 / 0.378 |
| 17 | 0.568 / 0.458 / 0.448 | 0.607 / 0.537 / 0.497 | 0.641 / 0.602 / 0.544 |
| 20 | 0.545 / 0.431 / 0.406 | 0.650 / 0.560 / 0.503 | 0.686 / 0.642 / 0.548 |
| 21 | 0.476 / 0.375 / 0.365 | 0.543 / 0.458 / 0.416 | 0.580 / 0.537 / 0.477 |
| 24 | 0.195 / 0.146 / 0.142 | 0.221 / 0.213 / 0.183 | 0.322 / 0.274 / 0.228 |

## Loss / drop by kind of transfer

| arm | k | within group | between groups | EU model | without 24: within / between |
|---|---|---|---|---|---|
| TESSERA v2 | 10 | 0.141 / 0.063 | 0.273 / 0.117 | 0.039 / 0.026 | 0.141 / 0.219 (1.55x) |
| TESSERA v2 | 50 | 0.114 / 0.056 | 0.228 / 0.115 | 0.090 / 0.053 | 0.114 / 0.191 (1.67x) |
| TESSERA v2 | 250 | 0.130 / 0.072 | 0.257 / 0.131 | 0.097 / 0.052 | 0.130 / 0.208 (1.60x) |
| Raw bands | 10 | 0.212 / 0.072 | 0.410 / 0.131 | 0.169 / 0.058 | 0.212 / 0.321 (1.51x) |
| Raw bands | 50 | 0.184 / 0.076 | 0.409 / 0.162 | 0.195 / 0.078 | 0.184 / 0.347 (1.89x) |
| Raw bands | 250 | 0.200 / 0.100 | 0.417 / 0.194 | 0.164 / 0.078 | 0.200 / 0.326 (1.63x) |
| AlphaEarth | 10 | 0.149 / 0.049 | 0.369 / 0.117 | 0.109 / 0.043 | 0.149 / 0.285 (1.91x) |
| AlphaEarth | 50 | 0.186 / 0.067 | 0.374 / 0.138 | 0.128 / 0.051 | 0.186 / 0.334 (1.80x) |
| AlphaEarth | 250 | 0.196 / 0.079 | 0.437 / 0.179 | 0.106 / 0.047 | 0.196 / 0.378 (1.92x) |

## Foreign pairs (of 26 within, 46 between) where AlphaEarth loses less

| k | kind | than TESSERA v2 | than Raw bands |
|---|---|---|---|
| 10 | within group | 13 of 26 | 17 of 26 |
| 10 | between groups | 13 of 46 | 30 of 46 |
| 50 | within group | 7 of 26 | 15 of 26 |
| 50 | between groups | 6 of 46 | 29 of 46 |
| 250 | within group | 7 of 26 | 17 of 26 |
| 250 | between groups | 6 of 46 | 17 of 46 |

## Zone model minus EU model

| arm | k | mean gap | own ahead |
|---|---|---|---|
| TESSERA v2 | 10 | 0.026 | 6 of 9 |
| TESSERA v2 | 50 | 0.053 | 8 of 9 |
| TESSERA v2 | 250 | 0.052 | 9 of 9 |
| Raw bands | 10 | 0.058 | 9 of 9 |
| Raw bands | 50 | 0.078 | 9 of 9 |
| Raw bands | 250 | 0.078 | 9 of 9 |
| AlphaEarth | 10 | 0.043 | 7 of 9 |
| AlphaEarth | 50 | 0.051 | 8 of 9 |
| AlphaEarth | 250 | 0.047 | 8 of 9 |

## F1 per species, own models, mean over supporting zones: TESSERA / raw bands / AlphaEarth

| species | k = 10 | k = 50 | k = 250 |
|---|---|---|---|
| wheat | 0.510 / 0.447 / 0.382 | 0.598 / 0.507 / 0.455 | 0.644 / 0.596 / 0.510 |
| barley | 0.432 / 0.329 / 0.267 | 0.564 / 0.447 / 0.335 | 0.623 / 0.583 / 0.399 |
| oats | 0.160 / 0.119 / 0.097 | 0.196 / 0.152 / 0.122 | 0.281 / 0.223 / 0.152 |
| maize | 0.671 / 0.567 / 0.577 | 0.663 / 0.638 / 0.615 | 0.718 / 0.692 / 0.647 |
| rapeseed | 0.607 / 0.441 / 0.403 | 0.645 / 0.558 / 0.465 | 0.702 / 0.652 / 0.542 |
| potatoes | 0.176 / 0.113 / 0.108 | 0.223 / 0.173 / 0.138 | 0.259 / 0.235 / 0.185 |
| dry_pulses | 0.167 / 0.105 / 0.089 | 0.234 / 0.165 / 0.128 | 0.269 / 0.236 / 0.175 |
| forage_legumes | 0.256 / 0.158 / 0.162 | 0.297 / 0.215 / 0.226 | 0.351 / 0.287 / 0.267 |
| grassland | 0.708 / 0.598 / 0.565 | 0.757 / 0.693 / 0.680 | 0.794 / 0.760 / 0.724 |
