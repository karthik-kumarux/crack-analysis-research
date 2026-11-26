"""Research implementation extracted from Notebook 06."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from itertools import product


# Notebook 06, cell 20
PIXEL_SIZE_UM = 3.96875


# Notebook 06, cell 20
def estimate_width(profile, alpha=0.5, sigma=1.0,
                   min_contrast=15):

    profile = np.asarray(profile, dtype=float)

    smooth = (
        gaussian_filter1d(profile, sigma)
        if sigma > 0 else profile.copy()
    )

    center = int(np.argmin(smooth))

    minimum = smooth[center]
    background = np.percentile(smooth, 80)
    contrast = background - minimum

    if contrast < min_contrast:
        return 0.0, contrast, False

    threshold = minimum + alpha * contrast

    left = right = center

    while left > 0 and smooth[left - 1] <= threshold:
        left -= 1

    while right < len(smooth) - 1:
        if smooth[right + 1] > threshold:
            break
        right += 1

    width = (right - left + 1) * PIXEL_SIZE_UM

    edge_flag = (
        left == 0 or right == len(smooth) - 1
    )

    return width, contrast, edge_flag


# Notebook 06, cell 22
ALPHAS = [0.35, 0.50, 0.65]


# Notebook 06, cell 22
SIGMAS = [0.0, 1.0, 2.0]


# Notebook 06, cell 22
PARAMETERS = list(product(ALPHAS, SIGMAS))


# Notebook 06, cell 22
def perturbation_analysis(profile):

    widths = []
    edge_flags = []

    for alpha, sigma in PARAMETERS:

        width, contrast, edge = estimate_width(
            profile,
            alpha=alpha,
            sigma=sigma
        )

        widths.append(width)
        edge_flags.append(edge)

    widths = np.asarray(widths)

    median = np.median(widths)

    mad = 1.4826 * np.median(
        np.abs(widths - median)
    )

    return {
        "ensemble_width": median,
        "instability_mad": mad,
        "instability_std": np.std(widths),
        "instability_range": np.ptp(widths),
        "instability_iqr": (
            np.percentile(widths, 75) -
            np.percentile(widths, 25)
        ),
        "zero_fraction": np.mean(widths == 0),
        "edge_fraction": np.mean(edge_flags)
    }


# Notebook 06, cell 43
def build_width_inputs(profiles):

    basic = []

    for profile in profiles:

        width, contrast, edge = estimate_width(profile)

        basic.append([
            width,
            contrast,
            int(edge),
            profile.mean(),
            profile.std()
        ])

    sections = np.array_split(profiles, 51, axis=1)

    means = np.column_stack([
        s.mean(axis=1) for s in sections
    ])

    minima = np.column_stack([
        s.min(axis=1) for s in sections
    ])

    return np.column_stack([
        np.asarray(basic),
        means,
        minima
    ])


# Notebook 06, cell 43
def generate_perturbations(profiles):

    yield "offset_minus", np.clip(profiles - 5, 0, 255)
    yield "offset_plus", np.clip(profiles + 5, 0, 255)

    center = np.median(profiles, axis=1, keepdims=True)

    yield "contrast_minus", np.clip(
        center + 0.95 * (profiles - center), 0, 255
    )

    yield "contrast_plus", np.clip(
        center + 1.05 * (profiles - center), 0, 255
    )

    yield "smooth_05", gaussian_filter1d(
        profiles, 0.5, axis=1
    )

    yield "smooth_10", gaussian_filter1d(
        profiles, 1.0, axis=1
    )



def canonical_width_inputs(profiles):
    """Build features from the full aligned profile matrix before fold slicing.

    Memory-order convention from notebook cell 113. Exact replay is specific
    to the recorded environment and original matrix, not guaranteed on subsets.
    """
    profiles = np.array(profiles, dtype=np.float64, order="F", copy=True)
    if profiles.ndim != 2 or profiles.shape[1] != 501 or not len(profiles):
        raise ValueError("Expected a nonempty (n, 501) profile matrix")
    if not np.isfinite(profiles).all():
        raise ValueError("Profiles must be finite")
    return build_width_inputs(profiles)
