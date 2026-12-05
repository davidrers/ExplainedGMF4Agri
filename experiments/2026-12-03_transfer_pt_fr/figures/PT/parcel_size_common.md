# Scores by parcel size, PT_2021_transfer_country

Scored on the 12 species supported here and in DE_2021_transfer_country, FR_2021_transfer_country: wheat, barley, oats, triticale, maize, potatoes, dry pulses, forage legumes, grassland, fallow, vegetables, orchards.

Test parcels by labelled pixels in the test chips: under 20 px 59,897 (49% of parcels, 4% of pixels), 20 to 99 px 43,905 (36% of parcels, 17% of pixels), 100 px or more 19,603 (16% of parcels, 79% of pixels).

**Macro-F1 on the scored species, per pixel, K = 100 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.144 | 0.252 | 0.367 |
| THOR S2+S1 | 0.128 | 0.196 | 0.326 |
| Prithvi 600M | 0.147 | 0.224 | 0.326 |
| TESSERA v2 | 0.176 | 0.297 | 0.463 |
| U-Net from scratch | 0.131 | 0.201 | 0.333 |

**Macro-F1 on the scored species, per pixel, K = 20 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.131 | 0.197 | 0.309 |
| THOR S2+S1 | 0.124 | 0.179 | 0.273 |
| Prithvi 600M | 0.132 | 0.194 | 0.273 |
| TESSERA v2 | 0.160 | 0.260 | 0.366 |
| U-Net from scratch | 0.128 | 0.183 | 0.289 |

**Macro-F1 on the scored species, per pixel, K = 5 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.117 | 0.164 | 0.229 |
| THOR S2+S1 | 0.121 | 0.172 | 0.261 |
| Prithvi 600M | 0.128 | 0.182 | 0.243 |
| TESSERA v2 | 0.153 | 0.256 | 0.377 |
| U-Net from scratch | 0.125 | 0.174 | 0.242 |

**Macro-F1 on the scored species, per parcel, K = 100 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.130 | 0.240 | 0.362 |
| THOR S2+S1 | 0.119 | 0.187 | 0.309 |
| Prithvi 600M | 0.137 | 0.212 | 0.327 |
| TESSERA v2 | 0.165 | 0.297 | 0.469 |
| U-Net from scratch | 0.127 | 0.192 | 0.328 |

**Macro-F1 on the scored species, per parcel, K = 20 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.120 | 0.189 | 0.300 |
| THOR S2+S1 | 0.116 | 0.176 | 0.276 |
| Prithvi 600M | 0.124 | 0.187 | 0.274 |
| TESSERA v2 | 0.143 | 0.259 | 0.382 |
| U-Net from scratch | 0.123 | 0.177 | 0.286 |

**Macro-F1 on the scored species, per parcel, K = 5 %**

| Arm | under 20 px | 20 to 99 px | 100 px or more |
|---|--:|--:|--:|
| TerraMind S2+S1 | 0.107 | 0.157 | 0.219 |
| THOR S2+S1 | 0.113 | 0.163 | 0.257 |
| Prithvi 600M | 0.116 | 0.175 | 0.236 |
| TESSERA v2 | 0.153 | 0.255 | 0.382 |
| U-Net from scratch | 0.119 | 0.171 | 0.239 |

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
