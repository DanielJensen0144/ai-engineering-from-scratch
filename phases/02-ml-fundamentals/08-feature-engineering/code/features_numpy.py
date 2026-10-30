import numpy as np
import numpy.random as rng
rng.seed(67)

def min_max_scale(x):
    x_min = np.min(x, axis=0)
    x_max = np.max(x, axis=0)
    if x_min == x_max:
        return np.zeros(x.shape[0])
    return (x - x_min) / (x_max - x_min)

def standardize(x, buffer=1e-9):
    return (x - x.mean(axis=0)) / (x.std(axis=0) + buffer)

def log_transform(x):
    return np.log1p(x)

def bin_values(x, n_bins=5):
    x_min = x.min(axis=0)
    x_max = x.max(axis=0)
    bin_width = (x_max - x_min) / n_bins
    if bin_width == 0:
        return np.zeros(x.shape[0])
    jenks = ((x - x_min) / bin_width).astype("int")
    jenks = np.clip(jenks, a_max=n_bins-1)
    return jenks

def quadratic_features(xi):
    d = len(xi)
    result = xi.copy()
    for i in range(d-1):
        result = np.append(result, xi[i]*xi[i:])
    return result