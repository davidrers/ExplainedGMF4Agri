# Scores by parcel size, FR_2021_transfer_country

Scored on the 12 species supported here and in DE_2021_transfer_country, PT_2021_transfer_country: wheat, barley, oats, triticale, maize, potatoes, dry pulses, forage legumes, grassland, fallow, vegetables, orchards.

Test parcels by labelled pixels in the test chips: under 20 px 8,151 (12% of parcels, 0% of pixels), 20 to 99 px 20,873 (30% of parcels, 6% of pixels), 100 px or more 39,834 (58% of parcels, 93% of pixels).

**Macro-F1 on the scored species, per pixel, K = 100 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.161 | 0.353 | 0.676 |
| THOR S2+S1 | 0.136 | 0.300 | 0.631 |
| Prithvi 600M | 0.155 | 0.367 | 0.645 |
| TESSERA v2 | 0.251 | 0.502 | 0.701 |
| U-Net from scratch | 0.179 | 0.391 | 0.627 |

**Macro-F1 on the scored species, per pixel, K = 20 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.143 | 0.288 | 0.566 |
| THOR S2+S1 | 0.123 | 0.228 | 0.479 |
| Prithvi 600M | 0.124 | 0.263 | 0.499 |
| TESSERA v2 | 0.244 | 0.492 | 0.658 |
| U-Net from scratch | 0.140 | 0.329 | 0.517 |

**Macro-F1 on the scored species, per pixel, K = 5 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.105 | 0.192 | 0.329 |
| THOR S2+S1 | 0.101 | 0.161 | 0.292 |
| Prithvi 600M | 0.108 | 0.211 | 0.367 |
| TESSERA v2 | 0.195 | 0.388 | 0.570 |
| U-Net from scratch | 0.118 | 0.268 | 0.429 |

**Macro-F1 on the scored species, per parcel, K = 100 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.153 | 0.350 | 0.657 |
| THOR S2+S1 | 0.131 | 0.297 | 0.604 |
| Prithvi 600M | 0.144 | 0.374 | 0.640 |
| TESSERA v2 | 0.240 | 0.523 | 0.727 |
| U-Net from scratch | 0.160 | 0.389 | 0.609 |

**Macro-F1 on the scored species, per parcel, K = 20 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.131 | 0.285 | 0.562 |
| THOR S2+S1 | 0.116 | 0.226 | 0.471 |
| Prithvi 600M | 0.114 | 0.259 | 0.498 |
| TESSERA v2 | 0.232 | 0.515 | 0.706 |
| U-Net from scratch | 0.129 | 0.329 | 0.525 |

**Macro-F1 on the scored species, per parcel, K = 5 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.097 | 0.191 | 0.324 |
| THOR S2+S1 | 0.094 | 0.157 | 0.285 |
| Prithvi 600M | 0.100 | 0.209 | 0.371 |
| TESSERA v2 | 0.170 | 0.388 | 0.580 |
| U-Net from scratch | 0.108 | 0.274 | 0.426 |

**Parcel accuracy, K = 100 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.447 | 0.753 | 0.904 |
| THOR S2+S1 | 0.436 | 0.711 | 0.881 |
| Prithvi 600M | 0.456 | 0.754 | 0.897 |
| TESSERA v2 | 0.497 | 0.824 | 0.924 |
| U-Net from scratch | 0.474 | 0.782 | 0.902 |

**Parcel accuracy, K = 20 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.443 | 0.720 | 0.868 |
| THOR S2+S1 | 0.429 | 0.675 | 0.822 |
| Prithvi 600M | 0.421 | 0.712 | 0.864 |
| TESSERA v2 | 0.498 | 0.824 | 0.918 |
| U-Net from scratch | 0.459 | 0.766 | 0.887 |

**Parcel accuracy, K = 5 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.414 | 0.670 | 0.812 |
| THOR S2+S1 | 0.422 | 0.652 | 0.780 |
| Prithvi 600M | 0.412 | 0.667 | 0.814 |
| TESSERA v2 | 0.493 | 0.797 | 0.892 |
| U-Net from scratch | 0.443 | 0.750 | 0.861 |
