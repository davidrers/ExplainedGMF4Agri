# Tables of the Estonian results report

## Test Macro-F1 per pixel

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind v1 L | 0.661 | 0.566 | 0.433 |
| THOR v1 L | 0.594 | 0.547 | 0.393 |
| Prithvi-EO-2.0 600M | 0.580 | 0.505 | 0.445 |
| TESSERA v2 M | 0.618 | 0.582 | 0.504 |
| AlphaEarth v1 | 0.523 | 0.497 | 0.449 |
| AgriFM (K = 100 % only) | 0.581 | not run | not run |
| TerraMind v1 L, fine-tuned | 0.598 | 0.562 | 0.351 |
| THOR v1 L, fine-tuned | 0.627 | 0.535 | 0.404 |
| Prithvi-EO-2.0 600M, fine-tuned | 0.613 | 0.540 | 0.394 |
| TESSERA v2 M, fine-tuned | 0.660 | 0.630 | 0.581 |
| U-Net from scratch | 0.616 | 0.564 | 0.467 |
| TESSERA v2 M, frozen control of the fine-tuning route | 0.604 | 0.572 | 0.543 |

## Test Macro-F1 per parcel

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind v1 L | 0.583 | 0.515 | 0.381 |
| THOR v1 L | 0.516 | 0.491 | 0.349 |
| Prithvi-EO-2.0 600M | 0.535 | 0.472 | 0.409 |
| TESSERA v2 M | 0.602 | 0.574 | 0.502 |
| AlphaEarth v1 | 0.484 | 0.455 | 0.425 |
| AgriFM (K = 100 % only) | 0.515 | not run | not run |
| TerraMind v1 L, fine-tuned | 0.545 | 0.511 | 0.316 |
| THOR v1 L, fine-tuned | 0.545 | 0.475 | 0.369 |
| Prithvi-EO-2.0 600M, fine-tuned | 0.545 | 0.492 | 0.371 |
| TESSERA v2 M, fine-tuned | 0.639 | 0.603 | 0.566 |
| U-Net from scratch | 0.553 | 0.520 | 0.446 |
| TESSERA v2 M, frozen control of the fine-tuning route | 0.591 | 0.557 | 0.529 |

## Test mIoU

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind v1 L | 0.570 | 0.461 | 0.334 |
| THOR v1 L | 0.490 | 0.435 | 0.295 |
| Prithvi-EO-2.0 600M | 0.479 | 0.398 | 0.338 |
| TESSERA v2 M | 0.515 | 0.471 | 0.394 |
| AlphaEarth v1 | 0.410 | 0.383 | 0.339 |
| AgriFM (K = 100 % only) | 0.471 | not run | not run |
| TerraMind v1 L, fine-tuned | 0.509 | 0.466 | 0.271 |
| THOR v1 L, fine-tuned | 0.525 | 0.431 | 0.300 |
| Prithvi-EO-2.0 600M, fine-tuned | 0.513 | 0.439 | 0.297 |
| TESSERA v2 M, fine-tuned | 0.568 | 0.527 | 0.482 |
| U-Net from scratch | 0.512 | 0.454 | 0.369 |
| TESSERA v2 M, frozen control of the fine-tuning route | 0.501 | 0.467 | 0.438 |

## Test pixel accuracy

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind v1 L | 0.830 | 0.775 | 0.712 |
| THOR v1 L | 0.790 | 0.755 | 0.685 |
| Prithvi-EO-2.0 600M | 0.792 | 0.741 | 0.695 |
| TESSERA v2 M | 0.788 | 0.770 | 0.729 |
| AlphaEarth v1 | 0.738 | 0.721 | 0.696 |
| AgriFM (K = 100 % only) | 0.772 | not run | not run |
| TerraMind v1 L, fine-tuned | 0.824 | 0.788 | 0.691 |
| THOR v1 L, fine-tuned | 0.802 | 0.754 | 0.682 |
| Prithvi-EO-2.0 600M, fine-tuned | 0.803 | 0.768 | 0.700 |
| TESSERA v2 M, fine-tuned | 0.821 | 0.791 | 0.768 |
| U-Net from scratch | 0.794 | 0.769 | 0.719 |
| TESSERA v2 M, frozen control of the fine-tuning route | 0.785 | 0.771 | 0.748 |

## Test parcel overall accuracy

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind v1 L | 0.787 | 0.742 | 0.689 |
| THOR v1 L | 0.753 | 0.727 | 0.673 |
| Prithvi-EO-2.0 600M | 0.763 | 0.723 | 0.677 |
| TESSERA v2 M | 0.798 | 0.784 | 0.755 |
| AlphaEarth v1 | 0.748 | 0.735 | 0.720 |
| AgriFM (K = 100 % only) | 0.754 | not run | not run |
| TerraMind v1 L, fine-tuned | 0.779 | 0.749 | 0.693 |
| THOR v1 L, fine-tuned | 0.758 | 0.711 | 0.669 |
| Prithvi-EO-2.0 600M, fine-tuned | 0.768 | 0.743 | 0.701 |
| TESSERA v2 M, fine-tuned | 0.821 | 0.793 | 0.777 |
| U-Net from scratch | 0.772 | 0.758 | 0.723 |
| TESSERA v2 M, frozen control of the fine-tuning route | 0.794 | 0.784 | 0.763 |

## Test parcel kappa

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind v1 L | 0.698 | 0.639 | 0.563 |
| THOR v1 L | 0.650 | 0.613 | 0.540 |
| Prithvi-EO-2.0 600M | 0.661 | 0.609 | 0.557 |
| TESSERA v2 M | 0.709 | 0.687 | 0.638 |
| AlphaEarth v1 | 0.637 | 0.617 | 0.596 |
| AgriFM (K = 100 % only) | 0.650 | not run | not run |
| TerraMind v1 L, fine-tuned | 0.686 | 0.649 | 0.556 |
| THOR v1 L, fine-tuned | 0.661 | 0.601 | 0.526 |
| Prithvi-EO-2.0 600M, fine-tuned | 0.668 | 0.639 | 0.572 |
| TESSERA v2 M, fine-tuned | 0.745 | 0.702 | 0.675 |
| U-Net from scratch | 0.676 | 0.656 | 0.600 |
| TESSERA v2 M, frozen control of the fine-tuning route | 0.702 | 0.688 | 0.657 |

## Best validation Macro-F1 over the 45 epochs

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind v1 L | 0.676 | 0.616 | 0.505 |
| THOR v1 L | 0.643 | 0.578 | 0.460 |
| Prithvi-EO-2.0 600M | 0.639 | 0.583 | 0.471 |
| TESSERA v2 M | 0.622 | 0.594 | 0.558 |
| AlphaEarth v1 | 0.530 | 0.506 | 0.455 |
| AgriFM (K = 100 % only) | 0.612 | not run | not run |
| TerraMind v1 L, fine-tuned | 0.687 | 0.624 | 0.515 |
| THOR v1 L, fine-tuned | 0.653 | 0.578 | 0.427 |
| Prithvi-EO-2.0 600M, fine-tuned | 0.655 | 0.588 | 0.479 |
| TESSERA v2 M, fine-tuned | 0.675 | 0.645 | 0.614 |
| U-Net from scratch | 0.625 | 0.562 | 0.477 |
| TESSERA v2 M, frozen control of the fine-tuning route | 0.620 | 0.589 | 0.564 |

## Epoch of the kept checkpoint (lowest validation loss)

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind v1 L | 13 | 12 | 12 |
| THOR v1 L | 7 | 14 | 9 |
| Prithvi-EO-2.0 600M | 7 | 8 | 10 |
| TESSERA v2 M | 34 | 22 | 4 |
| AlphaEarth v1 | 20 | 21 | 24 |
| AgriFM (K = 100 % only) | 24 | not run | not run |
| TerraMind v1 L, fine-tuned | 5 | 7 | 7 |
| THOR v1 L, fine-tuned | 8 | 9 | 9 |
| Prithvi-EO-2.0 600M, fine-tuned | 6 | 9 | 7 |
| TESSERA v2 M, fine-tuned | 8 | 5 | 5 |
| U-Net from scratch | 32 | 41 | 35 |
| TESSERA v2 M, frozen control of the fine-tuning route | 17 | 38 | 34 |

## Fit time, hours

| Arm | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| TerraMind v1 L | 1.0 | 1.0 | 0.7 |
| THOR v1 L | 0.9 | 0.8 | 0.6 |
| Prithvi-EO-2.0 600M | 1.5 | 1.1 | 0.8 |
| TESSERA v2 M | 0.9 | 0.8 | 0.5 |
| AlphaEarth v1 | 0.9 | 0.7 | 0.5 |
| AgriFM (K = 100 % only) | 1.1 | not run | not run |
| TerraMind v1 L, fine-tuned | 4.8 | 4.1 | 2.8 |
| THOR v1 L, fine-tuned | 8.0 | 7.0 | 4.7 |
| Prithvi-EO-2.0 600M, fine-tuned | 6.7 | 5.9 | 3.9 |
| TESSERA v2 M, fine-tuned | 25.8 | 6.2 | 2.5 |
| U-Net from scratch | 1.9 | 1.2 | 0.8 |
| TESSERA v2 M, frozen control of the fine-tuning route | 0.9 | 0.6 | 0.4 |

## Fine-tuned minus frozen

| Model | Readout | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|---|
| TerraMind v1 L | test, pixel | -0.063 | -0.004 | -0.082 |
| TerraMind v1 L | test, parcel | -0.038 | -0.004 | -0.065 |
| TerraMind v1 L | best validation | +0.012 | +0.008 | +0.010 |
| THOR v1 L | test, pixel | +0.033 | -0.012 | +0.011 |
| THOR v1 L | test, parcel | +0.029 | -0.016 | +0.020 |
| THOR v1 L | best validation | +0.010 | -0.000 | -0.033 |
| Prithvi-EO-2.0 600M | test, pixel | +0.033 | +0.034 | -0.051 |
| Prithvi-EO-2.0 600M | test, parcel | +0.009 | +0.020 | -0.038 |
| Prithvi-EO-2.0 600M | best validation | +0.016 | +0.004 | +0.008 |
| TESSERA v2 M | test, pixel | +0.042 | +0.047 | +0.077 |
| TESSERA v2 M | test, parcel | +0.037 | +0.028 | +0.063 |
| TESSERA v2 M | best validation | +0.053 | +0.051 | +0.056 |

## Labelled training parcels per class

| | K = 100 % | K = 20 % | K = 5 % |
|---|---|---|---|
| fewest | 332 | 67 | 17 |
| median | 1,477 | 296 | 74 |
| most | 43,330 | 8,666 | 2,167 |
| total | 86,909 | 17,390 | 4,354 |

## Published Estonian parcel Macro-F1 (DirPA, Table 6, plain cross-entropy, mean of five runs)

| Model | Classes | k = 1 | k = 5 | k = 10 | k = 20 | k = 100 |
|---|---|---|---|---|---|---|
| Transformer from scratch | 127 crop types | 0.049 | 0.094 | 0.115 | 0.117 | 0.174 |
| Presto, released weights | 127 crop types | 0.011 | 0.020 | 0.026 | 0.038 | 0.064 |
| Transformer from scratch | coarse groups | 0.209 | 0.233 | 0.261 | 0.272 | 0.307 |
| Presto, released weights | coarse groups | 0.152 | 0.195 | 0.203 | 0.213 | 0.255 |
