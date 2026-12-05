# Scores by parcel size, DE_2021_transfer_country

Scored on the 12 species supported here and in PT_2021_transfer_country, FR_2021_transfer_country: wheat, barley, oats, triticale, maize, potatoes, dry pulses, forage legumes, grassland, fallow, vegetables, orchards.

Test parcels by labelled pixels in the test chips: under 20 px 2,863 (6% of parcels, 0% of pixels), 20 to 99 px 13,115 (26% of parcels, 5% of pixels), 100 px or more 33,946 (68% of parcels, 95% of pixels).

**Macro-F1 on the scored species, per pixel, K = 100 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.166 | 0.417 | 0.729 |
| THOR S2+S1 | 0.167 | 0.353 | 0.671 |
| Prithvi 600M | 0.182 | 0.392 | 0.647 |
| TESSERA v2 | 0.335 | 0.567 | 0.733 |
| U-Net from scratch | 0.212 | 0.475 | 0.678 |

**Macro-F1 on the scored species, per pixel, K = 20 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.141 | 0.329 | 0.568 |
| THOR S2+S1 | 0.133 | 0.281 | 0.526 |
| Prithvi 600M | 0.150 | 0.302 | 0.500 |
| TESSERA v2 | 0.295 | 0.538 | 0.688 |
| U-Net from scratch | 0.189 | 0.424 | 0.573 |

**Macro-F1 on the scored species, per pixel, K = 5 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.111 | 0.234 | 0.406 |
| THOR S2+S1 | 0.110 | 0.215 | 0.395 |
| Prithvi 600M | 0.107 | 0.214 | 0.377 |
| TESSERA v2 | 0.279 | 0.474 | 0.633 |
| U-Net from scratch | 0.181 | 0.391 | 0.554 |

**Macro-F1 on the scored species, per parcel, K = 100 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.177 | 0.424 | 0.730 |
| THOR S2+S1 | 0.180 | 0.362 | 0.674 |
| Prithvi 600M | 0.185 | 0.390 | 0.645 |
| TESSERA v2 | 0.355 | 0.601 | 0.762 |
| U-Net from scratch | 0.228 | 0.492 | 0.681 |

**Macro-F1 on the scored species, per parcel, K = 20 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.149 | 0.330 | 0.585 |
| THOR S2+S1 | 0.140 | 0.280 | 0.533 |
| Prithvi 600M | 0.153 | 0.310 | 0.506 |
| TESSERA v2 | 0.317 | 0.580 | 0.726 |
| U-Net from scratch | 0.192 | 0.433 | 0.588 |

**Macro-F1 on the scored species, per parcel, K = 5 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.124 | 0.230 | 0.407 |
| THOR S2+S1 | 0.120 | 0.209 | 0.404 |
| Prithvi 600M | 0.113 | 0.213 | 0.379 |
| TESSERA v2 | 0.306 | 0.512 | 0.666 |
| U-Net from scratch | 0.193 | 0.400 | 0.561 |

**Parcel accuracy, K = 100 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.584 | 0.836 | 0.943 |
| THOR S2+S1 | 0.571 | 0.800 | 0.926 |
| Prithvi 600M | 0.609 | 0.843 | 0.931 |
| TESSERA v2 | 0.749 | 0.908 | 0.950 |
| U-Net from scratch | 0.669 | 0.876 | 0.937 |

**Parcel accuracy, K = 20 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.544 | 0.790 | 0.913 |
| THOR S2+S1 | 0.491 | 0.706 | 0.875 |
| Prithvi 600M | 0.563 | 0.795 | 0.900 |
| TESSERA v2 | 0.734 | 0.900 | 0.940 |
| U-Net from scratch | 0.648 | 0.865 | 0.923 |

**Parcel accuracy, K = 5 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.522 | 0.736 | 0.860 |
| THOR S2+S1 | 0.504 | 0.682 | 0.833 |
| Prithvi 600M | 0.505 | 0.716 | 0.857 |
| TESSERA v2 | 0.725 | 0.893 | 0.926 |
| U-Net from scratch | 0.631 | 0.843 | 0.903 |
