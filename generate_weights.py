from itertools import product

WEIGHT_VALUES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

WEIGHT_COMBINATIONS = [
    (a1, a2, a3)
    for a1, a2, a3 in product(WEIGHT_VALUES, repeat=3)
    if abs(a1 + a2 + a3 - 1.0) < 1e-9
]

print(f"Nombre de combinaisons : {len(WEIGHT_COMBINATIONS)}")

for weights in WEIGHT_COMBINATIONS:
    print(weights)