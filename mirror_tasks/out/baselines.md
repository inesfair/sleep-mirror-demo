# Baselines

Ground truth = BOAS 3-scorer consensus. **Balanced accuracy** = average of the per-stage hit rates, so rare stages count as much as N2; it is the main number. Accuracy = share of exact matches. n = number of answers scored (for the simulated experts: one per expert per epoch).

## Hard set (flagged epochs), test nights

| system | n | balanced acc | accuracy | recall W | recall N1 | recall N2 | recall N3 | recall R |
|---|---|---|---|---|---|---|---|---|
| YASA (pre-score for the target) | 312 | 0.72 | 0.54 | 0.83 | 0.55 | 0.51 | 1.00 | 0.71 |
| Simulated experts' labels | 1560 | 0.83 | 0.78 | 0.87 | 0.70 | 0.78 | 1.00 | 0.81 |
| Always N2 | 312 | 0.20 | 0.77 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 |
| Feature model (trained on train nights) | 312 | 0.45 | 0.77 | 0.33 | 0.59 | 0.85 | 0.00 | 0.50 |

## Easy set (random unflagged epochs), test nights

| system | n | balanced acc | accuracy | recall W | recall N1 | recall N2 | recall N3 | recall R |
|---|---|---|---|---|---|---|---|---|
| YASA (pre-score for the target) | 312 | 0.85 | 0.77 | 0.98 | 0.67 | 0.63 | 1.00 | 0.98 |
| Simulated experts' labels | - | - | - | - | - | - | - | - |
| Always N2 | 312 | 0.20 | 0.60 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 |
| Feature model (trained on train nights) | 312 | 0.69 | 0.90 | 0.94 | 0.67 | 0.88 | 0.00 | 0.98 |

## Hard set, dev nights

| system | n | balanced acc | accuracy | recall W | recall N1 | recall N2 | recall N3 | recall R |
|---|---|---|---|---|---|---|---|---|
| YASA (pre-score for the target) | 271 | 0.51 | 0.47 | 0.50 | 0.50 | 0.46 | 0.75 | 0.36 |
| Simulated experts' labels | 271 | 0.71 | 0.75 | 0.67 | 0.82 | 0.75 | 0.75 | 0.55 |
| Always N2 | 271 | 0.20 | 0.83 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 |
| Feature model (trained on train nights) | 271 | 0.49 | 0.75 | 0.17 | 0.68 | 0.80 | 0.25 | 0.55 |

## eval_small, hard part (stage-balanced, test nights)

| system | n | balanced acc | accuracy | recall W | recall N1 | recall N2 | recall N3 | recall R |
|---|---|---|---|---|---|---|---|---|
| YASA (pre-score for the target) | 89 | 0.74 | 0.65 | 0.83 | 0.55 | 0.57 | 1.00 | 0.77 |
| Simulated experts' labels | 445 | 0.83 | 0.77 | 0.87 | 0.70 | 0.73 | 1.00 | 0.83 |
| Always N2 | 89 | 0.20 | 0.34 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 |
| Feature model (trained on train nights) | 89 | 0.46 | 0.64 | 0.33 | 0.59 | 0.83 | 0.00 | 0.57 |

## eval_small, easy part (test nights)

| system | n | balanced acc | accuracy | recall W | recall N1 | recall N2 | recall N3 | recall R |
|---|---|---|---|---|---|---|---|---|
| YASA (pre-score for the target) | 60 | 0.94 | 0.85 | 1.00 | 1.00 | 0.71 | 1.00 | 1.00 |
| Simulated experts' labels | - | - | - | - | - | - | - | - |
| Always N2 | 60 | 0.20 | 0.52 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 |
| Feature model (trained on train nights) | 60 | 0.80 | 0.98 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 |

## Why the questions show no labels for neighbouring epochs

All flagged epochs, all 20 nights. These shortcuts are not available to the model.

| system | n | balanced acc | accuracy | recall W | recall N1 | recall N2 | recall N3 | recall R |
|---|---|---|---|---|---|---|---|---|
| Copy the previous epoch's consensus label | 2261 | 0.69 | 0.82 | 0.66 | 0.44 | 0.89 | 0.54 | 0.92 |
| Copy the previous epoch's YASA stage | 2261 | 0.49 | 0.47 | 0.61 | 0.27 | 0.47 | 0.54 | 0.57 |
| YASA for the epoch itself (shown to the model) | 2261 | 0.56 | 0.50 | 0.58 | 0.53 | 0.47 | 0.68 | 0.53 |

