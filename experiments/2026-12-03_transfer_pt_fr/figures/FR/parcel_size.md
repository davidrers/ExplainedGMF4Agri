# Scores by parcel size, FR_2021_transfer_country

Scored on the 21 supported species.

Test parcels by labelled pixels in the test chips: under 20 px 8,151 (12% of parcels, 0% of pixels), 20 to 99 px 20,873 (30% of parcels, 6% of pixels), 100 px or more 39,834 (58% of parcels, 93% of pixels).

**Macro-F1 on the scored species, per pixel, K = 100 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.156 | 0.357 | 0.648 |
| THOR S2+S1 | 0.145 | 0.315 | 0.615 |
| Prithvi 600M | 0.159 | 0.379 | 0.624 |
| TESSERA v2 | 0.262 | 0.525 | 0.683 |
| U-Net from scratch | 0.174 | 0.411 | 0.608 |

**Macro-F1 on the scored species, per pixel, K = 20 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.135 | 0.283 | 0.545 |
| THOR S2+S1 | 0.118 | 0.226 | 0.470 |
| Prithvi 600M | 0.130 | 0.276 | 0.487 |
| TESSERA v2 | 0.243 | 0.502 | 0.643 |
| U-Net from scratch | 0.137 | 0.335 | 0.508 |

**Macro-F1 on the scored species, per pixel, K = 5 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.106 | 0.175 | 0.330 |
| THOR S2+S1 | 0.098 | 0.151 | 0.302 |
| Prithvi 600M | 0.106 | 0.212 | 0.382 |
| TESSERA v2 | 0.222 | 0.431 | 0.576 |
| U-Net from scratch | 0.135 | 0.304 | 0.460 |

**Macro-F1 on the scored species, per parcel, K = 100 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.145 | 0.352 | 0.640 |
| THOR S2+S1 | 0.144 | 0.311 | 0.612 |
| Prithvi 600M | 0.143 | 0.376 | 0.631 |
| TESSERA v2 | 0.272 | 0.568 | 0.725 |
| U-Net from scratch | 0.159 | 0.421 | 0.613 |

**Macro-F1 on the scored species, per parcel, K = 20 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.121 | 0.280 | 0.548 |
| THOR S2+S1 | 0.110 | 0.223 | 0.465 |
| Prithvi 600M | 0.119 | 0.277 | 0.498 |
| TESSERA v2 | 0.258 | 0.540 | 0.694 |
| U-Net from scratch | 0.129 | 0.342 | 0.520 |

**Macro-F1 on the scored species, per parcel, K = 5 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.100 | 0.174 | 0.330 |
| THOR S2+S1 | 0.092 | 0.149 | 0.299 |
| Prithvi 600M | 0.098 | 0.211 | 0.393 |
| TESSERA v2 | 0.212 | 0.452 | 0.604 |
| U-Net from scratch | 0.125 | 0.312 | 0.476 |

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
