# Scores by parcel size, DE_2021_transfer_country

Scored on the 17 supported species.

Test parcels by labelled pixels in the test chips: under 20 px 2,863 (6% of parcels, 0% of pixels), 20 to 99 px 13,115 (26% of parcels, 5% of pixels), 100 px or more 33,946 (68% of parcels, 95% of pixels).

**Macro-F1 on the scored species, per pixel, K = 100 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.155 | 0.405 | 0.725 |
| THOR S2+S1 | 0.154 | 0.346 | 0.680 |
| Prithvi 600M | 0.166 | 0.387 | 0.657 |
| TESSERA v2 | 0.327 | 0.550 | 0.723 |
| U-Net from scratch | 0.203 | 0.470 | 0.683 |

**Macro-F1 on the scored species, per pixel, K = 20 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.127 | 0.307 | 0.572 |
| THOR S2+S1 | 0.118 | 0.260 | 0.557 |
| Prithvi 600M | 0.139 | 0.294 | 0.508 |
| TESSERA v2 | 0.292 | 0.521 | 0.688 |
| U-Net from scratch | 0.179 | 0.416 | 0.577 |

**Macro-F1 on the scored species, per pixel, K = 5 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.097 | 0.219 | 0.431 |
| THOR S2+S1 | 0.095 | 0.199 | 0.415 |
| Prithvi 600M | 0.090 | 0.205 | 0.407 |
| TESSERA v2 | 0.277 | 0.464 | 0.633 |
| U-Net from scratch | 0.165 | 0.377 | 0.548 |

**Macro-F1 on the scored species, per parcel, K = 100 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.163 | 0.410 | 0.721 |
| THOR S2+S1 | 0.171 | 0.356 | 0.679 |
| Prithvi 600M | 0.171 | 0.389 | 0.661 |
| TESSERA v2 | 0.365 | 0.589 | 0.753 |
| U-Net from scratch | 0.223 | 0.491 | 0.692 |

**Macro-F1 on the scored species, per parcel, K = 20 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.134 | 0.312 | 0.586 |
| THOR S2+S1 | 0.124 | 0.260 | 0.554 |
| Prithvi 600M | 0.138 | 0.302 | 0.517 |
| TESSERA v2 | 0.328 | 0.567 | 0.721 |
| U-Net from scratch | 0.181 | 0.431 | 0.585 |

**Macro-F1 on the scored species, per parcel, K = 5 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.106 | 0.219 | 0.432 |
| THOR S2+S1 | 0.105 | 0.195 | 0.420 |
| Prithvi 600M | 0.094 | 0.205 | 0.412 |
| TESSERA v2 | 0.317 | 0.500 | 0.657 |
| U-Net from scratch | 0.174 | 0.393 | 0.556 |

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
