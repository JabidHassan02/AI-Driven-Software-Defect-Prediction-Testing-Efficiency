import warnings

from utils.experiment_utils import effective_n_splits, safe_scale_pos_weight


assert abs(safe_scale_pos_weight([0, 0, 0, 1, 1]) - 1.5) < 1e-12
assert safe_scale_pos_weight([1, 1, 1]) == 1.0

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    n_splits = effective_n_splits([0, 0, 0, 1, 1], 5)
    assert n_splits == 2
    assert caught

print("Experiment utility tests passed.")
