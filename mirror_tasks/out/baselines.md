# Baselines on the checkable sleep-staging tasks

Ground truth = BOAS 3-scorer consensus. Accuracy = share of exact matches. Balanced accuracy = average of per-stage recall, so rare stages (N1, N3, W) count as much as N2.

## test, all scored epochs

| system | n | accuracy | balanced acc | recall W | recall N1 | recall N2 | recall N3 | recall R |
|---|---|---|---|---|---|---|---|---|
| YASA (argmax) | 2251 | 0.38 | 0.63 | 0.74 | 0.42 | 0.33 | 1.00 | 0.68 |
| Simulated annotator's label | 2251 | 0.84 | 0.85 | 0.85 | 0.75 | 0.85 | 1.00 | 0.81 |
| Always N2 | 2251 | 0.82 | 0.20 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 |
| Feature model (trained on train nights) | 2251 | 0.79 | 0.44 | 0.15 | 0.58 | 0.83 | 0.00 | 0.62 |

## test, flagged only

| system | n | accuracy | balanced acc | recall W | recall N1 | recall N2 | recall N3 | recall R |
|---|---|---|---|---|---|---|---|---|
| YASA (argmax) | 1560 | 0.54 | 0.72 | 0.83 | 0.55 | 0.51 | 1.00 | 0.71 |
| Simulated annotator's label | 1560 | 0.78 | 0.83 | 0.87 | 0.70 | 0.78 | 1.00 | 0.81 |
| Always N2 | 1560 | 0.77 | 0.20 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 |
| Feature model (trained on train nights) | 1560 | 0.83 | 0.48 | 0.17 | 0.68 | 0.89 | 0.00 | 0.64 |

## test, corrected confident YASA epochs

| system | n | accuracy | balanced acc | recall W | recall N1 | recall N2 | recall N3 | recall R |
|---|---|---|---|---|---|---|---|---|
| YASA (argmax) | 691 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | - | 0.00 |
| Simulated annotator's label | 691 | 0.97 | 0.84 | 0.75 | 0.91 | 0.98 | - | 0.73 |
| Always N2 | 691 | 0.93 | 0.25 | 0.00 | 0.00 | 1.00 | - | 0.00 |
| Feature model (trained on train nights) | 691 | 0.69 | 0.29 | 0.00 | 0.26 | 0.73 | - | 0.18 |

## eval_small (stage-balanced)

| system | n | accuracy | balanced acc | recall W | recall N1 | recall N2 | recall N3 | recall R |
|---|---|---|---|---|---|---|---|---|
| YASA (argmax) | 125 | 0.67 | 0.73 | 0.83 | 0.50 | 0.47 | 1.00 | 0.83 |
| Simulated annotator's label | 125 | 0.80 | 0.83 | 0.87 | 0.70 | 0.70 | 1.00 | 0.90 |
| Always N2 | 125 | 0.24 | 0.20 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 |
| Feature model (trained on train nights) | 125 | 0.56 | 0.47 | 0.17 | 0.67 | 0.90 | 0.00 | 0.60 |

## dev

| system | n | accuracy | balanced acc | recall W | recall N1 | recall N2 | recall N3 | recall R |
|---|---|---|---|---|---|---|---|---|
| YASA (argmax) | 396 | 0.32 | 0.40 | 0.50 | 0.19 | 0.33 | 0.67 | 0.29 |
| Simulated annotator's label | 396 | 0.82 | 0.76 | 0.67 | 0.91 | 0.81 | 0.78 | 0.64 |
| Always N2 | 396 | 0.78 | 0.20 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 |
| Feature model (trained on train nights) | 396 | 0.65 | 0.43 | 0.17 | 0.39 | 0.73 | 0.22 | 0.64 |

## Who is right on the test epochs

| annotator right | YASA right | epochs |
|---|---|---|
| True | True | 766 |
| True | False | 1124 |
| False | True | 84 |
| False | False | 277 |
