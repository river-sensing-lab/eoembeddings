
import numpy as np
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA


def visualize_embedding(
    embeddings,
    percentiles=(2, 98),
    channel_axis=-1,
    sample_size=100_000,
    random_state=42,
    plot=True,
    figsize=(10, 10),
):
    """
    Visualize spatial embeddings as a PCA-based RGB composite.

    Parameters
    ----------
    embeddings : numpy.ndarray
        Three-dimensional embedding array.
        By default, shape is (height, width, dimensions).
    percentiles : tuple of float, default=(2, 98)
        Lower and upper percentiles for RGB contrast stretching.
    channel_axis : int, default=-1
        Axis containing the embedding dimensions.
        Use 0 for channel-first arrays.
    sample_size : int or None, default=100000
        Maximum number of pixels used to fit the PCA.
        If None, all valid pixels are used.
    random_state : int, default=42
        Random seed for reproducibility.
    plot : bool, default=True
        Whether to display the RGB composite.
    figsize : tuple, default=(10, 10)
        Size of the matplotlib figure.

    Returns
    -------
    numpy.ndarray
        RGB composite with shape (height, width, 3).
        Values range from 0 to 1.
        Invalid pixels are represented by NaN.
    """

    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.ndim != 3:
        raise ValueError("Embeddings must be a 3D array.")

    if not 0 <= percentiles[0] < percentiles[1] <= 100:
        raise ValueError("Invalid contrast percentiles.")

    if sample_size is not None and sample_size < 3:
        raise ValueError("sample_size must be at least 3.")

    # Move embedding dimensions to the last axis
    embeddings = np.moveaxis(embeddings, channel_axis, -1)

    height, width, dimensions = embeddings.shape

    if dimensions < 3:
        raise ValueError("At least 3 embedding dimensions are required.")

    # Flatten spatial dimensions
    X = embeddings.reshape(-1, dimensions)

    # Identify valid pixels
    valid = np.isfinite(X).all(axis=1)
    X_valid = X[valid]

    if len(X_valid) < 3:
        raise ValueError("Not enough valid pixels for PCA.")

    # Sample pixels for fitting PCA
    if sample_size is not None and len(X_valid) > sample_size:
        rng = np.random.default_rng(random_state)

        indices = rng.choice(
            len(X_valid),
            size=sample_size,
            replace=False,
        )

        X_sample = X_valid[indices]

    else:
        X_sample = X_valid

    # Fit PCA
    pca = PCA(
        n_components=3,
        random_state=random_state,
    )

    pca.fit(X_sample)

    # Transform all valid pixels
    components = pca.transform(X_valid)

    # Percentile-based contrast stretching
    lower, upper = np.percentile(
        components,
        percentiles,
        axis=0,
    )

    denominator = upper - lower
    denominator[denominator == 0] = 1

    rgb_valid = np.clip(
        (components - lower) / denominator,
        0,
        1,
    )

    # Reconstruct spatial RGB array
    rgb = np.full(
        (height * width, 3),
        np.nan,
        dtype=np.float32,
    )

    rgb[valid] = rgb_valid
    rgb = rgb.reshape(height, width, 3)

    # Display RGB composite
    if plot:
        fig, ax = plt.subplots(figsize=figsize)

        ax.imshow(np.nan_to_num(rgb, nan=0.0))
        ax.set_title("PCA RGB composite")
        ax.axis("off")

        plt.tight_layout()
        plt.show()

    return rgb
