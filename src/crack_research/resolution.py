"""Research implementation extracted from Notebook 06."""

import numpy as np


# Notebook 06, cell 115
DEGRADATION_FACTORS = [1, 2, 5, 10, 15, 20]


# Notebook 06, cell 115
SAMPLING_PHASES = [0.0, 0.25, 0.50, 0.75]


# Notebook 06, cell 115
N_SAMPLES = 501


# Notebook 06, cell 115
SCANNER_PIXEL_UM = 3.96875


# Notebook 06, cell 115
def degrade_profiles(profiles, factor, phase=0.0):

    profiles = np.asarray(
        profiles,
        dtype=np.float64
    )

    assert profiles.ndim == 2
    assert profiles.shape[1] == N_SAMPLES
    assert np.isfinite(profiles).all()

    assert factor >= 1
    assert 0 <= phase < 1

    # Original-resolution identity operation
    if factor == 1 and phase == 0:

        return np.array(
            profiles,
            order="F",
            copy=True
        )

    assert factor > 1

    n_rows, n_samples = profiles.shape

    x_original = np.arange(
        n_samples,
        dtype=float
    )

    spacing = float(factor)

    offset = phase * spacing

    # Coarse sampling grid
    k_min = int(
        np.floor(-offset / spacing)
    ) - 1

    k_max = int(
        np.ceil(
            (n_samples - 1 - offset) / spacing
        )
    ) + 1

    coarse_centers = (
        np.arange(k_min, k_max + 1)
        * spacing
        + offset
    )

    coarse_edges = np.concatenate([
        coarse_centers - spacing / 2,
        [coarse_centers[-1] + spacing / 2]
    ])

    # Cumulative integral of the original
    # piecewise-constant pixel brightness
    cumulative = np.column_stack([
        np.zeros(n_rows),
        np.cumsum(profiles, axis=1)
    ])

    def integrated_brightness(positions):

        # Original pixel centres are 0 ... 500.
        # Pixel support is -0.5 ... 500.5.
        q = positions + 0.5

        clipped = np.clip(
            q, 0, n_samples
        )

        indices = np.minimum(
            np.floor(clipped).astype(int),
            n_samples - 1
        )

        fraction = clipped - indices

        result = (
            cumulative[:, indices]
            + profiles[:, indices] * fraction
        )

        # Constant extension at profile boundaries
        result += (
            profiles[:, :1]
            * np.minimum(q, 0)
        )

        result += (
            profiles[:, -1:]
            * np.maximum(q - n_samples, 0)
        )

        return result

    integral_values = integrated_brightness(
        coarse_edges
    )

    # Average brightness across each coarse pixel
    coarse_profiles = (
        np.diff(integral_values, axis=1)
        / spacing
    )

    # Linear interpolation back to 501 samples
    right_indices = np.searchsorted(
        coarse_centers,
        x_original,
        side="right"
    )

    right_indices = np.clip(
        right_indices,
        1,
        len(coarse_centers) - 1
    )

    left_indices = right_indices - 1

    interpolation_weight = (
        (
            x_original
            - coarse_centers[left_indices]
        )
        /
        (
            coarse_centers[right_indices]
            - coarse_centers[left_indices]
        )
    )

    reconstructed = (
        coarse_profiles[:, left_indices]
        * (1 - interpolation_weight)
        +
        coarse_profiles[:, right_indices]
        * interpolation_weight
    )

    # Preserve the verified numerical convention
    return np.asfortranarray(
        reconstructed,
        dtype=np.float64
    )
