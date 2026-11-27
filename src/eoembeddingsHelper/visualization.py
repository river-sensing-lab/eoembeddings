
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import rasterio
import folium

from sklearn.decomposition import PCA
from rasterio.warp import (
    calculate_default_transform,
    reproject,
    transform_bounds,
    Resampling,
)
from rasterio.transform import array_bounds


def visualize_embedding(
    embeddings,
    percentiles=(2, 98),
    channel_axis=-1,
    sample_size=100_000,
    random_state=42,
    plot=True,
    interactive=False,
    output_path=None,
    figsize=(10, 10),
    opacity=0.8,
    basemap="OpenStreetMap",
):
    """
    Visualize Earth embeddings using a PCA RGB composite.

    Parameters
    ----------
    embeddings : numpy.ndarray or str or Path
        Three-dimensional embedding array or GeoTIFF path.
    percentiles : tuple of float
        Lower and upper contrast stretching percentiles.
    channel_axis : int
        Embedding dimension axis for NumPy inputs.
        Ignored for GeoTIFF inputs.
    sample_size : int or None
        Maximum number of pixels used for fitting PCA.
    random_state : int
        Random seed for reproducibility.
    plot : bool
        Display a static matplotlib plot.
    interactive : bool
        Return an interactive Leaflet map.
    output_path : str or Path or None
        Optional path for georeferenced RGB GeoTIFF.
    figsize : tuple
        Size of the static figure.
    opacity : float
        Opacity of the interactive raster overlay.
    basemap : str
        Folium basemap name.

    Returns
    -------
    numpy.ndarray or folium.Map
        RGB array with values between 0 and 1,
        or a Folium map if interactive=True.
    """

    profile = None

    # Read input
    if isinstance(embeddings, (str, Path)):

        with rasterio.open(embeddings) as src:
            profile = src.profile.copy()

            data = (
                src.read(masked=True)
                .astype(np.float32)
                .filled(np.nan)
            )

        data = np.moveaxis(data, 0, -1)

    else:
        data = (
            np.ma.asarray(embeddings, dtype=np.float32)
            .filled(np.nan)
        )

        if data.ndim != 3:
            raise ValueError("Expected a 3D embedding array.")

        data = np.moveaxis(data, channel_axis, -1)

    # Check georeferencing
    if interactive or output_path is not None:
        if profile is None or profile["crs"] is None:
            raise ValueError(
                "Georeferenced output and interactive maps "
                "require a GeoTIFF with a valid CRS."
            )

    # Calculate RGB composite
    rgb = _pca_rgb(
        data,
        percentiles=percentiles,
        sample_size=sample_size,
        random_state=random_state,
    )

    # Export GeoTIFF
    if output_path is not None:
        _write_rgb_geotiff(rgb, profile, output_path)

    # Static visualization
    if plot:
        fig, ax = plt.subplots(figsize=figsize)

        valid = np.isfinite(rgb).all(axis=-1)

        rgba = np.dstack([
            np.nan_to_num(rgb, nan=0.0),
            valid.astype(np.float32),
        ])

        ax.imshow(rgba)
        ax.set_title("Embedding PCA RGB composite")
        ax.axis("off")

        plt.tight_layout()
        plt.show()

    # Interactive visualization
    if interactive:
        return _create_leaflet_map(
            rgb,
            profile,
            opacity=opacity,
            basemap=basemap,
        )

    return rgb



def _pca_rgb(
    data,
    percentiles=(2, 98),
    sample_size=100_000,
    random_state=42,
):
    """Calculate a PCA-based RGB composite."""

    if data.ndim != 3:
        raise ValueError("Expected a 3D embedding array.")

    height, width, dimensions = data.shape

    if dimensions < 3:
        raise ValueError("At least 3 dimensions are required.")

    if not 0 <= percentiles[0] < percentiles[1] <= 100:
        raise ValueError("Invalid contrast percentiles.")

    if sample_size is not None and sample_size < 3:
        raise ValueError("sample_size must be at least 3.")

    X = data.reshape(-1, dimensions)

    valid = np.isfinite(X).all(axis=1)
    X_valid = X[valid]

    if len(X_valid) < 3:
        raise ValueError("Not enough valid pixels for PCA.")

    # Sample pixels for fitting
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

    # Fit and apply PCA
    pca = PCA(
        n_components=3,
        random_state=random_state,
    )

    pca.fit(X_sample)

    components = pca.transform(X_valid)

    # Contrast stretching
    lower, upper = np.percentile(
        components,
        percentiles,
        axis=0,
    )

    scale = upper - lower
    scale[scale == 0] = 1

    rgb_valid = np.clip(
        (components - lower) / scale,
        0,
        1,
    )

    # Restore spatial dimensions
    rgb = np.full(
        (height * width, 3),
        np.nan,
        dtype=np.float32,
    )

    rgb[valid] = rgb_valid

    return rgb.reshape(height, width, 3)



def _write_rgb_geotiff(rgb, profile, output_path):
    """Write a georeferenced RGB GeoTIFF."""

    height, width, _ = rgb.shape

    valid = np.isfinite(rgb).all(axis=-1)

    rgb_uint8 = np.round(
        np.clip(
            np.nan_to_num(rgb, nan=0.0),
            0,
            1,
        ) * 255
    ).astype(np.uint8)

    output_profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 3,
        "dtype": "uint8",
        "crs": profile["crs"],
        "transform": profile["transform"],
        "compress": "deflate",
        "photometric": "RGB",
        "tiled": True,
    }

    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):

        with rasterio.open(
            output_path,
            "w",
            **output_profile,
        ) as dst:

            dst.write(
                np.moveaxis(rgb_uint8, -1, 0)
            )

            dst.write_mask(
                valid.astype(np.uint8) * 255
            )

def _create_leaflet_map(
    rgb,
    profile,
    opacity=0.8,
    basemap="OpenStreetMap",
    max_size=2048,
):
    """Create an interactive Leaflet RGB overlay."""

    height, width, _ = rgb.shape

    src_crs = profile["crs"]
    src_transform = profile["transform"]

    src_bounds = array_bounds(
        height,
        width,
        src_transform,
    )

    dst_crs = "EPSG:3857"

    dst_transform, dst_width, dst_height = (
        calculate_default_transform(
            src_crs,
            dst_crs,
            width,
            height,
            *src_bounds,
        )
    )

    # Limit browser image dimensions
    scale = min(
        1.0,
        max_size / max(dst_width, dst_height),
    )

    new_width = max(1, int(dst_width * scale))
    new_height = max(1, int(dst_height * scale))

    dst_transform = dst_transform * dst_transform.scale(
        dst_width / new_width,
        dst_height / new_height,
    )

    dst_width = new_width
    dst_height = new_height

    # Reproject RGB channels
    dst_rgb = np.full(
        (dst_height, dst_width, 3),
        np.nan,
        dtype=np.float32,
    )

    for band in range(3):

        reproject(
            source=rgb[:, :, band],
            destination=dst_rgb[:, :, band],
            src_transform=src_transform,
            src_crs=src_crs,
            src_nodata=np.nan,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )

    # Generate RGBA image
    valid = np.isfinite(dst_rgb).all(axis=-1)

    rgba = np.dstack([
        np.clip(
            np.nan_to_num(dst_rgb, nan=0.0),
            0,
            1,
        ),
        valid.astype(np.float32),
    ])

    rgba = np.round(rgba * 255).astype(np.uint8)

    # Calculate geographic bounds
    bounds_3857 = array_bounds(
        dst_height,
        dst_width,
        dst_transform,
    )

    west, south, east, north = transform_bounds(
        dst_crs,
        "EPSG:4326",
        *bounds_3857,
    )

    bounds = [
        [south, west],
        [north, east],
    ]

    # Initialize Leaflet map
    m = folium.Map(
        location=[
            (south + north) / 2,
            (west + east) / 2,
        ],
        tiles=basemap,
        control_scale=True,
    )

    folium.raster_layers.ImageOverlay(
        image=rgba,
        bounds=bounds,
        opacity=opacity,
        name="Embedding PCA RGB",
        interactive=True,
        mercator_project=False,
    ).add_to(m)

    folium.LayerControl().add_to(m)

    m.fit_bounds(bounds)

    return m
