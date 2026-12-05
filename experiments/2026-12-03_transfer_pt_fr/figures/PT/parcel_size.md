# Scores by parcel size, PT_2021_transfer_country

Scored on the 15 supported species.

Test parcels by labelled pixels in the test chips: under 20 px 59,897 (49% of parcels, 4% of pixels), 20 to 99 px 43,905 (36% of parcels, 17% of pixels), 100 px or more 19,603 (16% of parcels, 79% of pixels).

**Macro-F1 on the scored species, per pixel, K = 100 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.176 | 0.286 | 0.401 |
| THOR S2+S1 | 0.155 | 0.228 | 0.358 |
| Prithvi 600M | 0.172 | 0.256 | 0.362 |
| TESSERA v2 | 0.211 | 0.335 | 0.490 |
| U-Net from scratch | 0.164 | 0.241 | 0.360 |

**Macro-F1 on the scored species, per pixel, K = 20 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.157 | 0.234 | 0.346 |
| THOR S2+S1 | 0.152 | 0.213 | 0.316 |
| Prithvi 600M | 0.156 | 0.227 | 0.308 |
| TESSERA v2 | 0.200 | 0.307 | 0.409 |
| U-Net from scratch | 0.147 | 0.209 | 0.317 |

**Macro-F1 on the scored species, per pixel, K = 5 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.148 | 0.201 | 0.272 |
| THOR S2+S1 | 0.132 | 0.182 | 0.277 |
| Prithvi 600M | 0.137 | 0.195 | 0.268 |
| TESSERA v2 | 0.191 | 0.293 | 0.398 |
| U-Net from scratch | 0.152 | 0.211 | 0.272 |

**Macro-F1 on the scored species, per parcel, K = 100 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.161 | 0.275 | 0.399 |
| THOR S2+S1 | 0.146 | 0.218 | 0.341 |
| Prithvi 600M | 0.161 | 0.243 | 0.364 |
| TESSERA v2 | 0.198 | 0.344 | 0.499 |
| U-Net from scratch | 0.157 | 0.234 | 0.359 |

**Macro-F1 on the scored species, per parcel, K = 20 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.145 | 0.224 | 0.340 |
| THOR S2+S1 | 0.141 | 0.208 | 0.316 |
| Prithvi 600M | 0.147 | 0.220 | 0.313 |
| TESSERA v2 | 0.182 | 0.314 | 0.430 |
| U-Net from scratch | 0.142 | 0.203 | 0.314 |

**Macro-F1 on the scored species, per parcel, K = 5 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.137 | 0.193 | 0.267 |
| THOR S2+S1 | 0.126 | 0.171 | 0.271 |
| Prithvi 600M | 0.124 | 0.187 | 0.262 |
| TESSERA v2 | 0.190 | 0.299 | 0.412 |
| U-Net from scratch | 0.145 | 0.208 | 0.278 |

**Parcel accuracy, K = 100 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.556 | 0.656 | 0.807 |
| THOR S2+S1 | 0.546 | 0.600 | 0.757 |
| Prithvi 600M | 0.534 | 0.627 | 0.785 |
| TESSERA v2 | 0.616 | 0.720 | 0.815 |
| U-Net from scratch | 0.576 | 0.643 | 0.770 |

**Parcel accuracy, K = 20 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.533 | 0.621 | 0.775 |
| THOR S2+S1 | 0.523 | 0.589 | 0.726 |
| Prithvi 600M | 0.520 | 0.606 | 0.766 |
| TESSERA v2 | 0.611 | 0.720 | 0.806 |
| U-Net from scratch | 0.550 | 0.604 | 0.741 |

**Parcel accuracy, K = 5 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.519 | 0.576 | 0.737 |
| THOR S2+S1 | 0.457 | 0.489 | 0.669 |
| Prithvi 600M | 0.505 | 0.571 | 0.719 |
| TESSERA v2 | 0.613 | 0.712 | 0.805 |
| U-Net from scratch | 0.552 | 0.620 | 0.741 |
