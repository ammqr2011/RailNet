import numpy as np

from .codec import current_codec


def analyze_unique_values(raw):

    unique_values, counts = np.unique(raw, return_counts=True)

    values_float = current_codec().to_f64(unique_values)

    return (unique_values, counts.astype(np.float64), values_float)


# ============================================================
# WEIGHTED 1D K-MEANS INITIALIZATION
# ============================================================
