import pandas as pd

from utils.effort import calculate_p_opt, calculate_recall_at_cutoff


df = pd.DataFrame(
    {
        "label": [1, 1, 0, 0],
        "prob": [0.9, 0.8, 0.2, 0.1],
        "cost": [1, 1, 1, 1],
    }
)

p_opt, ranked, details = calculate_p_opt(df, return_details=True)
recall_50 = calculate_recall_at_cutoff(ranked, cutoff_ratio=0.5)

assert abs(p_opt - 1.0) < 1e-9
assert abs(details["auc_model"] - details["auc_optimal"]) < 1e-9
assert abs(recall_50 - 1.0) < 1e-9

print("Effort metric tests passed.")
