"""
Visualization subpackage for tommy_utils.

This subpackage provides utilities for creating publication-quality visualizations
including statistical plots, brain surface/volume plots, and figure styling.

Modules
-------
style : Figure styling utilities
plots : Statistical and general plotting functions
brain : Brain visualization functions
"""

# Import from brain module
from .brain import (
    combine_images,
    create_depth_map,
    draw_umap,
    make_layers_dict,
    mask_nifti,
    numpy_to_surface,
    plot_brain_values,
    plot_brain_volume,
    plot_colorbar,
    plot_surf_data,
    resample_surface,
    sigmoid,
    threshold_cbar,
    threshold_tstats,
    vol_to_surf,
)

# Import from plots module
from .plots import (
    chunkwise,
    kde_boxplot,
    plot_correlation_matrices,
    plot_regressor_raster,
    scatter_barplot,
    scatter_boxplot,
)

# Import from style module
from .style import figure_style

__all__ = [
    # Style
    "figure_style",
    # Plots
    "chunkwise",
    "scatter_boxplot",
    "kde_boxplot",
    "scatter_barplot",
    "plot_correlation_matrices",
    "plot_regressor_raster",
    # Brain
    "plot_brain_volume",
    "plot_brain_values",
    "vol_to_surf",
    "numpy_to_surface",
    "resample_surface",
    "plot_surf_data",
    "make_layers_dict",
    "create_depth_map",
    "mask_nifti",
    "threshold_tstats",
    "threshold_cbar",
    "sigmoid",
    "combine_images",
    "draw_umap",
    "plot_colorbar",
]
