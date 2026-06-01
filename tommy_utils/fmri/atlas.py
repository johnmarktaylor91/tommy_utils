"""
Utilities for working with brain atlases.

This module provides functions for loading, combining, and manipulating brain atlases.
It supports various atlas formats and handles region overlaps and priorities.
"""

import glob as _glob
import os
import xml.etree.ElementTree as ET

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.image import resample_to_img
from tqdm import tqdm

from ..config.paths import get_atlas_dir

# Import visualization for surface transformations
from ..visualization import numpy_to_surface, vol_to_surf

# Get the data directory from centralized config
DATA_DIR = str(get_atlas_dir())


ATLAS_REGIONS = {
    "glasser": {
        "sensory_auditory": ["Early auditory", "A4", "A5"],
        "early_visual": ["V1", "V2", "V3"],
        "late_visual": ["LOC", "FFC", "PHA"],
        "language": ["PSL", "STG", "STS", "TE1", "IFJ", "IFS"],
        "multimodal": ["PostCin", "AntCin", "POS", "TPOJ", "mPFC"],
    }
}


# visfAtlas (Rosenke et al. 2021) functional region definitions.
# NOTE: The visfAtlas hemispheres are NOT symmetric. The left hemisphere carries
# the two character regions (pOTS/IOS-characters) which the right lacks, while the
# right hemisphere adds TOS-places, which the left lacks. This holds for BOTH the
# FreeSurfer surface .annot files and the MNI152 volume (33 parcels = 17 lh + 16 rh).
# Each hemisphere's region set is read directly from its own source (surface: the
# per-hemi .annot name table; volume: the bundled FSL .xml).
def load_combined_atlas(
    target_density="41k", prob_threshold=0.3, overlap_threshold=0.5
):
    """Load and combine multiple brain atlases into a single unified atlas.

    This function loads multiple atlases (Fedorenko, Glasser, and visual ROIs) and combines them
    into a single atlas based on priority order. The combined atlas preserves the original area
    names while handling overlapping regions according to the specified priority.

    Parameters:
    -----------
    target_density : str, optional
        Target surface density (default: '41k')
    prob_threshold : float, optional
        Threshold for probability maps (default: 0.3)
    overlap_threshold : float, optional
        Threshold for considering regions as overlapping (default: 0.5)

    Returns:
    --------
    tuple
        (combined_atlas, combined_labels)
        - combined_atlas: numpy array containing the combined atlas data
        - combined_labels: pandas.DataFrame with columns:
            - Parcel Index: unique label in combined atlas
            - Aggregate Label: atlas name (e.g., 'ToM', 'language', etc.)
            - Area Names: comma-separated list of original area names
    """

    # Step 1: Load Fedorenko atlases (language, ToM, MD)
    # These are probability-based atlases that are thresholded to create binary masks
    fedorenko_atlases = ["language", "ToM", "MD"]
    all_atlases = [
        load_fedorenko_atlas(
            atlas_type=atlas,
            target_density=target_density,
            return_type="thresholded",
            prob_threshold=prob_threshold,  # Threshold for probability maps
        )
        for atlas in fedorenko_atlases
    ]
    all_atlases, labels = [list(x) for x in zip(*all_atlases)]

    # Step 2: Load Glasser atlas
    # This is a structural atlas with predefined regions
    glasser, glasser_labels = load_glasser_atlas(
        atlas_format="surface",
        target_density=target_density,
        data_dir=DATA_DIR,
        regions=["Early auditory", "A4", "A5"],
    )

    # Step 3: Load visual ROIs atlas
    # This contains visual stream regions from NSD dataset
    visual_atlas, visual_labels = load_visual_rois(
        atlas_type="nsd_streams", target_density=target_density, data_dir=DATA_DIR
    )

    # Step 4: Prepare atlases for combination
    # Order matters for the combination process
    atlas_names = ["visual"] + ["auditory"] + fedorenko_atlases
    all_atlases = [visual_atlas] + [glasser] + all_atlases
    labels = [visual_labels] + [glasser_labels] + labels

    atlas_priority = ["ToM", "MD", "language", "visual", "auditory"]
    # Step 5: Combine atlases with priority order
    # Priority determines which atlas takes precedence in overlapping regions
    # Higher priority atlases (earlier in list) override lower priority ones
    combined_atlas, combined_labels = combine_atlases(
        all_atlases,
        atlas_names=atlas_names,
        atlas_labels=labels,
        overlap_threshold=overlap_threshold,  # Full overlap required for replacement
        atlas_priority=atlas_priority,  # Priority order
    )

    return combined_atlas, combined_labels


def load_atlas_set(
    atlases,
    target_density="41k",
    prob_threshold=0.3,
    overlap_threshold=0.5,
    atlas_priority=None,
):
    """Load and combine a user-specified set of atlases.

    A flexible alternative to load_combined_atlas that lets callers choose
    which atlases to include and explicitly control the priority order.

    Parameters
    ----------
    atlases : list of str
        Which atlases to include. Supported values:
          'visual'   — NSD streams visual regions
          'MD'       — Fedorenko MD network
          'language' — Fedorenko language network
          'ToM'      — Fedorenko ToM network
          'auditory' — Glasser auditory regions (Early auditory, A4, A5)
          'visfatlas' — visfAtlas functional visual regions (surface, 17 regions)
    target_density : str
        Target surface density (default: '41k').
    prob_threshold : float
        Probability threshold for Fedorenko atlas thresholding (default: 0.3).
    overlap_threshold : float
        Threshold for considering regions as overlapping (default: 0.5).
    atlas_priority : list or None
        Explicit priority order, e.g. ['visual', 'MD'] means visual wins
        overlapping voxels over MD. If None, uses input order of atlases.

    Returns
    -------
    combined_atlas : np.ndarray
    combined_labels : pd.DataFrame
        Columns: Parcel Index, Area Name, Aggregate Label, Overlapping Regions.
        Visual regions have Aggregate Label set to their shorthand name
        (e.g. 'early', 'midventral', 'ventral', 'midlateral', 'lateral',
        'midparietal', 'parietal').
    """
    _FEDORENKO = {"MD", "language", "ToM"}
    atlas_list, atlas_names, atlas_labels = [], [], []

    for name in atlases:
        if name == "visual":
            data, labels = load_visual_rois(
                atlas_type="nsd_streams",
                target_density=target_density,
                data_dir=DATA_DIR,
            )
        elif name in _FEDORENKO:
            data, labels = load_fedorenko_atlas(
                atlas_type=name,
                target_density=target_density,
                return_type="thresholded",
                prob_threshold=prob_threshold,
            )
        elif name == "auditory":
            data, labels = load_glasser_atlas(
                atlas_format="surface",
                target_density=target_density,
                data_dir=DATA_DIR,
                regions=["Early auditory", "A4", "A5"],
            )
        elif name == "visfatlas":
            data, labels = load_visfatlas_atlas(
                atlas_format="surface",
                target_density=target_density,
                data_dir=DATA_DIR,
            )
        else:
            raise ValueError(
                f"Unknown atlas: {name!r}. Choose from "
                "{'visual', 'MD', 'language', 'ToM', 'auditory', 'visfatlas'}"
            )
        atlas_list.append(data)
        atlas_names.append(name)
        atlas_labels.append(labels)

    combined_atlas, combined_labels = combine_atlases(
        atlas_list,
        atlas_names=atlas_names,
        atlas_labels=atlas_labels,
        overlap_threshold=overlap_threshold,
        atlas_priority=atlas_priority,
    )

    # Promote visual shorthands: set Aggregate Label = Area Name for visual parcels
    if "visual" in atlases:
        visual_mask = combined_labels["Aggregate Label"] == "visual"
        combined_labels.loc[visual_mask, "Aggregate Label"] = combined_labels.loc[
            visual_mask, "Area Name"
        ]

    # Promote visfAtlas region names: set Aggregate Label = Area Name
    if "visfatlas" in atlases:
        visf_mask = combined_labels["Aggregate Label"] == "visfatlas"
        combined_labels.loc[visf_mask, "Aggregate Label"] = combined_labels.loc[
            visf_mask, "Area Name"
        ]

    return combined_atlas, combined_labels


# Helper Functions
def _get_region_label(label_df, label, atlas_name):
    """Get the region label from the label DataFrame.

    Args:
        label_df (pd.DataFrame): DataFrame containing label mappings
        label (int): Region label to look up
        atlas_name (str): Name of the source atlas

    Returns:
        str: Region label
    """
    if label_df is None:
        return atlas_name

    label_info = label_df[label_df["Parcel Index"] == int(label)]
    if not label_info.empty:
        return label_info["Aggregate Label"].iloc[0]
    return f"unknown_{label}"


def _find_overlapping_regions(
    atlas_list, atlas_names, atlas_labels, overlap_threshold=0.5
):
    """Find all regions and their overlaps across atlases.

    Args:
        atlas_list (list): List of numpy arrays, each representing an atlas
        atlas_names (list): List of names for each atlas
        atlas_labels (list): List of label DataFrames for each atlas
        overlap_threshold (float): Threshold for considering regions as overlapping

    Returns:
        tuple: (regions, overlaps)
            - regions: dict mapping region labels to (atlas_name, label) tuples
            - overlaps: dict mapping region labels to list of overlapping region labels
    """
    # Initialize dictionaries to store regions and their overlaps
    regions = {}  # Maps region_label -> (atlas_name, label)
    overlaps = {}  # Maps region_label -> [overlapping_region_labels]

    # Step 1: Collect all regions from each atlas
    for atlas_idx, (atlas, atlas_name) in enumerate(zip(atlas_list, atlas_names)):
        label_df = atlas_labels[atlas_idx] if atlas_labels is not None else None

        # Get unique non-zero labels in this atlas
        unique_labels = np.unique(atlas)
        unique_labels = unique_labels[unique_labels != 0]

        # Store each region
        for label in unique_labels:
            region_label = _get_region_label(label_df, label, atlas_name)
            regions[region_label] = (atlas_name, label)
            overlaps[region_label] = []

    # Step 2: Find overlaps between regions
    for atlas_idx, (atlas, atlas_name) in enumerate(zip(atlas_list, atlas_names)):
        label_df = atlas_labels[atlas_idx] if atlas_labels is not None else None

        # Get unique non-zero labels in this atlas
        unique_labels = np.unique(atlas)
        unique_labels = unique_labels[unique_labels != 0]

        # Check each region for overlaps with other atlases
        for label in unique_labels:
            region_label = _get_region_label(label_df, label, atlas_name)
            region_mask = atlas == label

            # Check overlap with all other atlases
            for other_idx, (other_atlas, other_name) in enumerate(
                zip(atlas_list, atlas_names)
            ):
                if other_idx == atlas_idx:
                    continue

                other_label_df = (
                    atlas_labels[other_idx] if atlas_labels is not None else None
                )

                # Check overlap with each region in other atlas
                for other_label in np.unique(other_atlas)[1:]:  # Skip 0
                    other_mask = other_atlas == other_label
                    other_region_label = _get_region_label(
                        other_label_df, other_label, other_name
                    )

                    # Calculate overlap ratio in both directions
                    overlap_ratio_forward = np.sum(region_mask & other_mask) / np.sum(
                        region_mask
                    )
                    overlap_ratio_backward = np.sum(region_mask & other_mask) / np.sum(
                        other_mask
                    )

                    # Record overlap if either direction exceeds threshold
                    if (
                        overlap_ratio_forward >= overlap_threshold
                        or overlap_ratio_backward >= overlap_threshold
                    ):
                        # Record overlap in both directions
                        if other_region_label not in overlaps[region_label]:
                            overlaps[region_label].append(other_region_label)
                        if region_label not in overlaps[other_region_label]:
                            overlaps[other_region_label].append(region_label)

    return regions, overlaps


# Atlas Loading Functions
def load_fedorenko_probabilities(
    atlas_type="language", target_density="10k", data_dir=None
):
    """Load raw probability maps from Fedorenko atlas.

    Args:
        atlas_type (str): Type of atlas to load ('language', 'MD', or 'ToM')
        target_density (str): Target density for surface data (e.g. '10k', '32k', etc)
        data_dir (str): Base directory containing atlas files (default: module data directory)

    Returns:
        tuple: (probabilities, labels)
            - probabilities: numpy array with probability values
            - labels: pandas.DataFrame with columns 'Parcel Index' and 'Aggregate Label'
    """
    if data_dir is None:
        data_dir = DATA_DIR

    # Dictionary mapping atlas types to their filenames
    atlas_fns = {
        "language": {
            "prob_top10": {"lh": "LH_LanA_n804.nii.gz", "rh": "RH_LanA_n804.nii.gz"}
        },
        "MD": {"prob_top10": "MDloc_n691_top10%_atlas.nii"},
        "ToM": {"prob_top10": "ToMloc_n198_top10%_atlas.nii"},
    }

    data_dir = os.path.join(data_dir, "fedorenko", atlas_type)

    if atlas_type == "language":
        # Load left and right hemisphere language atlas files
        hemis = []
        for hemi, fn in atlas_fns[atlas_type]["prob_top10"].items():
            fn = os.path.join(data_dir, fn)
            hemis.append(nib.load(fn).get_fdata().squeeze())

        # Load and concatenate data
        probabilities = np.concatenate(hemis)

    elif atlas_type in ["MD", "ToM"]:
        prob_top10_fn = os.path.join(data_dir, atlas_fns[atlas_type]["prob_top10"])
        atlas_data = nib.load(prob_top10_fn)

        # Convert volume to surface
        surfs, data = vol_to_surf(atlas_data, target_density=target_density)
        probabilities = np.concatenate([v.darrays[0].data for k, v in data.items()])

    else:
        raise ValueError(f"Unknown atlas type: {atlas_type}")

    if target_density is not None:
        surfs, data = numpy_to_surface(probabilities, target_density=target_density)
        probabilities = np.concatenate([v.darrays[0].data for k, v in data.items()])

    # Create labels DataFrame
    labels = pd.DataFrame(
        {
            "Parcel Index": [1],
            "Aggregate Label": [f"{atlas_type}_network_probabilities"],
        }
    )

    return probabilities, labels


def load_fedorenko_parcels(atlas_type="language", target_density="10k", data_dir=None):
    """Load parcel labels from Fedorenko atlas.

    Args:
        atlas_type (str): Type of atlas to load ('language', 'MD', or 'ToM')
        target_density (str): Target density for surface data (e.g. '10k', '32k', etc)
        data_dir (str): Base directory containing atlas files (default: module data directory)

    Returns:
        tuple: (parcels, labels)
            - parcels: numpy array with parcel indices
            - labels: pandas.DataFrame with columns 'Parcel Index' and 'Aggregate Label'
    """
    if data_dir is None:
        data_dir = DATA_DIR

    # Dictionary mapping atlas types to their filenames
    atlas_fns = {
        "language": {
            "parcels": "allParcels_language_SN220.nii",
            "parcel_labels": "allParcels_language_SN220.txt",
        },
        "MD": {
            "parcels": "allParcels-MD-HE197.nii",
            "parcel_labels": "allParcels-MD-HE197.txt",
        },
        "ToM": {"parcels": "allParcels_ToM.nii", "parcel_labels": "allParcels_ToM.txt"},
    }

    data_dir = os.path.join(data_dir, "fedorenko", atlas_type)

    # Load parcel labels
    labels_fn = os.path.join(data_dir, atlas_fns[atlas_type]["parcel_labels"])
    with open(labels_fn, "r") as f:
        parcel_labels = [line.strip() for line in f.readlines() if line.strip()]

    # Load original parcels
    if atlas_type == "language":
        parcels_fn = os.path.join(data_dir, atlas_fns[atlas_type]["parcels"])
        parcels_nii = nib.load(parcels_fn)
        _, data = vol_to_surf(
            parcels_nii, target_density=target_density, method="nearest"
        )
        parcels = np.concatenate([v.darrays[0].data for k, v in data.items()])
    else:
        parcels_fn = os.path.join(data_dir, atlas_fns[atlas_type]["parcels"])
        parcels_nii = nib.load(parcels_fn)
        _, data = vol_to_surf(
            parcels_nii, target_density=target_density, method="nearest"
        )
        parcels = np.concatenate([v.darrays[0].data for k, v in data.items()])

    # Create labels DataFrame
    labels = pd.DataFrame(
        {
            "Parcel Index": range(1, len(parcel_labels) + 1),
            "Aggregate Label": parcel_labels,
        }
    )

    return np.round(parcels), labels


def load_fedorenko_atlas(
    atlas_type="language",
    target_density="10k",
    prob_threshold=0.3,
    return_type="thresholded",
    data_dir=None,
):
    """Load Fedorenko atlas data with options for different return types.

    Args:
        atlas_type (str): Type of atlas to load ('language', 'MD', or 'ToM')
        target_density (str): Target density for surface data (e.g. '10k', '32k', etc)
        prob_threshold (float): Threshold value below which data will be set to 0 (only used if return_type is 'thresholded')
        return_type (str): Type of data to return:
            - 'probabilities': Raw probability maps
            - 'parcels': Original parcel labels
            - 'thresholded': Parcels after thresholding by probabilities
        data_dir (str): Base directory containing atlas files (default: module data directory)

    Returns:
        tuple: (atlas_data, labels)
            - atlas_data: numpy array with requested data type
            - labels: pandas.DataFrame with columns 'Parcel Index' and 'Aggregate Label'
    """
    if data_dir is None:
        data_dir = DATA_DIR

    if return_type == "probabilities":
        return load_fedorenko_probabilities(atlas_type, target_density, data_dir)

    elif return_type == "parcels":
        return load_fedorenko_parcels(atlas_type, target_density, data_dir)

    elif return_type == "thresholded":
        # Load probabilities and threshold them
        probs, _ = load_fedorenko_probabilities(atlas_type, target_density, data_dir)
        probs[probs < prob_threshold] = 0

        # Load original parcel labels for reference
        parcels, parcel_labels = load_fedorenko_parcels(
            atlas_type, target_density, data_dir
        )

        # Threshold parcels by probabilities
        parcels[probs == 0] = 0

        return parcels, parcel_labels

    else:
        raise ValueError(f"Unknown return_type: {return_type}")


def load_visual_rois(
    atlas_type="nsd_streams", target_density="10k", regions=None, data_dir=None
):
    """Load visual ROI atlases from MGZ files.

    Args:
        atlas_type (str): Type of visual ROIs to load ('nsd_streams' or 'Kastner2015')
        target_density (str): Target density for surface data (e.g. '10k', '32k', etc)
        regions (list, optional): List of region names to include. If None, includes all regions.
        data_dir (str): Directory containing atlas files (default: module data directory)

    Returns:
        tuple: (atlas, labels)
            - atlas: Combined left and right hemisphere atlas data
            - labels: pandas.DataFrame with columns 'Parcel Index' and 'Aggregate Label'
    """
    if data_dir is None:
        data_dir = DATA_DIR

    # Set atlas-specific paths and files
    if atlas_type == "nsd_streams":
        label_file = "streams.mgz.ctab"
        atlas_prefix = "streams"
    elif atlas_type == "Kastner2015":
        label_file = "Kastner2015.mgz.ctab"
        atlas_prefix = "Kastner2015"
    else:
        raise ValueError(
            f"Unknown atlas_type: {atlas_type}. Must be 'nsd_streams' or 'Kastner2015'"
        )

    # Load label mappings
    mapping_df = pd.read_csv(
        os.path.join(data_dir, atlas_type, label_file),
        delimiter=" ",
        header=None,
        index_col=0,
    )

    # Convert to consistent DataFrame format
    labels = pd.DataFrame(
        {"Parcel Index": mapping_df.index, "Aggregate Label": mapping_df[1]}
    ).reset_index(drop=True)

    # Filter labels if specific regions requested
    if regions is not None:
        labels = labels[labels["Aggregate Label"].isin(regions)]
        if len(labels) == 0:
            raise ValueError(f"None of the requested regions {regions} were found")

    # Load data for each hemisphere
    atlas = {}
    for hemi in ["lh", "rh"]:
        mgz_file = os.path.join(data_dir, atlas_type, f"{hemi}.{atlas_prefix}.mgz")
        atlas[hemi] = nib.load(mgz_file).get_fdata()

    # Combine hemispheres
    atlas_data = np.squeeze(np.vstack([atlas["lh"], atlas["rh"]]))

    # Filter atlas data to only include requested regions
    if regions is not None:
        mask = np.isin(atlas_data, labels["Parcel Index"])
        atlas_data[~mask] = 0

    if target_density is not None:
        surfs, data = numpy_to_surface(
            atlas_data, target_density=target_density, method="nearest"
        )
        atlas_data = np.concatenate([v.darrays[0].data for k, v in data.items()])

    return atlas_data, labels


def load_glasser_atlas(
    atlas_format="surface",
    target_density="10k",
    nifti_fn=None,
    data_dir=None,
    regions=None,
    aggregate_column="Aggregate Label",
):
    """Load Glasser atlas in either surface or volume format.

    Args:
        atlas_format (str): Format to load atlas in - either 'surface' or 'volume'
        target_density (str): Target density for surface data (e.g. '10k', '32k', etc)
        nifti_fn (str, optional): Path to reference nifti file for resampling volume atlas
        data_dir (str): Directory containing atlas files (default: module data directory)
        regions (list, optional): List of region names to include. If None, includes all regions.
        aggregate_column (str, optional): Column name to use for aggregating regions. Default is 'Aggregate Label'.

    Returns:
        tuple: (atlas, labels)
            - atlas: Atlas data in requested format
            - labels: pandas.DataFrame with columns:
                - Parcel Index: unique label in combined atlas
                - [aggregate_column]: aggregate label used for grouping
                - Area Names: comma-separated list of original area names
    """
    if data_dir is None:
        data_dir = DATA_DIR

    # Load and process labels
    labels = pd.read_csv(
        os.path.join(data_dir, "glasser", "Glasser_Aggregate_Mapping.csv")
    )

    # Clean up aggregate labels
    labels[aggregate_column] = (
        labels[aggregate_column].str.split("(").str[0].str.strip()
    )
    labels.loc[labels[aggregate_column].isin(["STGa", "STGd"]), aggregate_column] = (
        "STG"
    )
    labels.loc[labels[aggregate_column].isin(["STSv"]), aggregate_column] = "STS"

    # Filter labels if specific regions requested
    if regions is not None:
        labels = labels[labels[aggregate_column].isin(regions)]
        if len(labels) == 0:
            raise ValueError(f"None of the requested regions {regions} were found")

    if atlas_format == "surface":
        from neuromaps.images import annot_to_gifti
        from neuromaps.transforms import fsaverage_to_fsaverage

        # Process both hemispheres
        hemis = {"left": "L", "right": "R"}
        glasser = {}

        for hemi, code in hemis.items():
            # Load annotation file
            annot_file = os.path.join(data_dir, "glasser", f"{hemi[0]}h.HCP-MMP1.annot")

            # Convert to GIFTI
            gifti = annot_to_gifti(parcellation=(annot_file,))[0]
            glasser[f"map_{hemi}"] = gifti.darrays[0].data

            # Downsample to target density
            gifti_resampled = fsaverage_to_fsaverage(
                gifti, target_density=target_density, hemi=code, method="nearest"
            )[0]

            glasser[f"map_{hemi}"] = gifti_resampled.darrays[0].data

        atlas_data = np.concatenate([glasser["map_left"], glasser["map_right"]])

        # Filter atlas data to only include requested regions
        if regions is not None:
            mask = np.isin(atlas_data, labels["Parcel Index"])
            atlas_data[~mask] = 0

        # Create mapping from aggregate labels to parcel indices and area names
        label_to_indices = {}
        label_to_areas = {}
        for _, row in labels.iterrows():
            agg_label = row[aggregate_column]
            if agg_label not in label_to_indices:
                label_to_indices[agg_label] = []
                label_to_areas[agg_label] = []
            label_to_indices[agg_label].append(row["Parcel Index"])
            label_to_areas[agg_label].append(row["Area Name"])

        # Create new atlas with combined regions
        new_atlas = np.zeros_like(atlas_data)
        new_labels = []
        next_label = 1

        for agg_label, indices in label_to_indices.items():
            # Create mask for all regions with this aggregate label
            mask = np.zeros_like(atlas_data, dtype=bool)
            for idx in indices:
                mask |= atlas_data == idx

            # Assign new label to all voxels in the combined region
            new_atlas[mask] = next_label

            # Add to new labels
            new_labels.append(
                {
                    "Parcel Index": next_label,
                    "Aggregate Label": agg_label,
                    "Area Names": ", ".join(sorted(set(label_to_areas[agg_label]))),
                }
            )

            next_label += 1

        atlas_data = new_atlas
        labels = pd.DataFrame(new_labels)

        return atlas_data, labels

    elif atlas_format == "volume":
        from nilearn.image import resample_to_img

        atlas = nib.load(
            os.path.join(data_dir, "glasser", "MNI_Glasser_HCP_v1.0.nii.gz")
        )

        if nifti_fn is not None:
            atlas = resample_to_img(atlas, nifti_fn, interpolation="nearest")

        # Filter atlas data to only include requested regions if needed
        if regions is not None:
            data = atlas.get_fdata()
            mask = np.isin(data, labels["Parcel Index"])
            data[~mask] = 0
            atlas = nib.Nifti1Image(data, atlas.affine, atlas.header)

        # Create mapping from aggregate labels to parcel indices and area names
        label_to_indices = {}
        label_to_areas = {}
        for _, row in labels.iterrows():
            agg_label = row[aggregate_column]
            if agg_label not in label_to_indices:
                label_to_indices[agg_label] = []
                label_to_areas[agg_label] = []
            label_to_indices[agg_label].append(row["Parcel Index"])
            label_to_areas[agg_label].append(row["Area Name"])

        # Create new atlas with combined regions
        data = atlas.get_fdata()
        new_data = np.zeros_like(data)
        new_labels = []
        next_label = 1

        for agg_label, indices in label_to_indices.items():
            # Create mask for all regions with this aggregate label
            mask = np.zeros_like(data, dtype=bool)
            for idx in indices:
                mask |= data == idx

            # Assign new label to all voxels in the combined region
            new_data[mask] = next_label

            # Add to new labels
            new_labels.append(
                {
                    "Parcel Index": next_label,
                    aggregate_column: agg_label,
                    "Area Names": ", ".join(sorted(set(label_to_areas[agg_label]))),
                }
            )

            next_label += 1

        atlas = nib.Nifti1Image(new_data, atlas.affine, atlas.header)
        labels = pd.DataFrame(new_labels)

        return atlas, labels

    else:
        raise ValueError("atlas_format must be either 'surface' or 'volume'")


def _resolve_visfatlas_regions(regions):
    """Expand a user `regions` list into fine-grained visfAtlas region names.

    Accepts either fine region names (e.g. 'mFus-faces') or category names
    (e.g. 'faces'). Category names are expanded to their member regions.

    Args:
        regions (list of str): Requested regions and/or categories.

    Returns:
        list of str: Fine-grained region names, de-duplicated, order preserved.

    Raises:
        ValueError: If a name matches neither a region nor a category.
    """
    # All valid fine region names, including volume-only ones (e.g. TOS-places)
    # that live in the category map but not in the surface region list.
    valid_regions = {r for members in VISFATLAS_CATEGORIES.values() for r in members}
    resolved = []
    for name in regions:
        if name in VISFATLAS_CATEGORIES:
            resolved.extend(VISFATLAS_CATEGORIES[name])
        elif name in valid_regions:
            resolved.append(name)
        else:
            raise ValueError(
                f"Unknown visfAtlas region or category: {name!r}. "
                f"Choose regions from {sorted(valid_regions)} or categories "
                f"from {list(VISFATLAS_CATEGORIES)}."
            )
    # De-duplicate while preserving order
    seen = set()
    return [r for r in resolved if not (r in seen or seen.add(r))]


def _region_to_category(region):
    """Return the functional category for a fine-grained visfAtlas region."""
    for category, members in VISFATLAS_CATEGORIES.items():
        if region in members:
            return category
    return region


def load_visfatlas_atlas(
    atlas_format="surface",
    target_density="10k",
    nifti_fn=None,
    data_dir=None,
    regions=None,
    aggregate=False,
    return_type=None,
    prob_threshold=0.2,
):
    """Load the visfAtlas (Rosenke et al. 2021) functional visual atlas.

    The visfAtlas defines 17 functionally-defined regions in visual cortex
    (face-, body-, character-, and place-selective regions, area hMT, and
    retinotopic regions v1-v3). Surface format is read from fsaverage
    FreeSurfer .annot files; volume format is read from the MNI152 NIfTI.

    The atlas distribution can be downloaded from:
        http://download.brainvoyager.com/data/visfAtlas.zip

    Args:
        atlas_format (str): 'surface' or 'volume'.
        target_density (str): Surface density (e.g. '10k', '41k'). Surface only.
        nifti_fn (str, optional): Reference NIfTI for resampling the volume.
            Volume only.
        data_dir (str, optional): Directory containing atlas files
            (default: module data directory).
        regions (list, optional): Fine region names (e.g. 'mFus-faces') and/or
            category names (e.g. 'faces') to include. If None, includes all.
        aggregate (bool): If True, collapse the 17 regions into the 6
            functional categories (faces, bodies, characters, places, motion,
            retinotopic). Default False.
        return_type (str, optional): Surface only. One of 'labels', 'probabilities',
            'thresholded'. None resolves to the format default: surface->'labels',
            volume->'labels'. 'labels' = integer region indices (categorical MPM);
            'probabilities' = per-vertex probability (0-1) from the .label files;
            'thresholded' = labels with vertices below prob_threshold set to 0.
        prob_threshold (float): Probability floor for return_type='thresholded'
            (default 0.2 = the atlas authors' published floor, N=19 subjects).

    Returns:
        tuple: (atlas, labels)
            - atlas: vertex array (surface) or Nifti1Image (volume).
            - labels: pandas.DataFrame with columns 'Parcel Index',
              'Aggregate Label' (region or category), and 'Area Name'.
              Volume additionally includes a 'Hemisphere' column ('lh'/'rh').
    """
    if data_dir is None:
        data_dir = DATA_DIR

    requested = (
        _resolve_visfatlas_regions(regions) if regions is not None else None
    )

    if atlas_format == "surface":
        resolved_return = "labels" if return_type is None else return_type
        if resolved_return not in ("labels", "probabilities", "thresholded"):
            raise ValueError(
                f"return_type must be 'labels', 'probabilities', or "
                f"'thresholded' (got {return_type!r})."
            )
        return _load_visfatlas_surface(
            target_density, data_dir, requested, aggregate,
            resolved_return, prob_threshold,
        )
    elif atlas_format == "volume":
        if return_type in ("probabilities", "thresholded"):
            raise NotImplementedError(
                "probabilistic/thresholded return_type is surface-only; the "
                "bundled volume provides categorical MPM labels."
            )
        return _load_visfatlas_volume(
            nifti_fn, data_dir, requested, aggregate
        )
    else:
        raise ValueError("atlas_format must be either 'surface' or 'volume'")


def _combine_hemi_annot_labels(lh_data, lh_names, rh_data, rh_names):
    """Relabel two hemispheres' annot vertex arrays into a shared region space.

    Each hemisphere's .annot carries its OWN ordered name table; the integer in
    the vertex array indexes into that hemi's names. The two visfAtlas hemispheres
    are NOT symmetric (lh has pOTS/IOS-characters and no TOS; rh has TOS-places and
    no characters), so a single fixed name list cannot be reused across hemis.

    This function maps each hemi's labels through its own name table, assigning a
    shared integer to each unique region name (so a region present in both hemis
    collapses to one index) while giving hemi-unique regions their own index.

    Args:
        lh_data (np.ndarray): Left-hemi vertex label integers (indexes lh_names).
        lh_names (list of str): Left-hemi annot name table (index 0 = background).
        rh_data (np.ndarray): Right-hemi vertex label integers (indexes rh_names).
        rh_names (list of str): Right-hemi annot name table (index 0 = background).

    Returns:
        tuple: (atlas_data, index_to_region)
            - atlas_data: concatenated [lh, rh] vertex array with shared integer labels.
            - index_to_region: dict mapping shared integer label -> region name.
    """
    def _norm(name):
        return name.decode() if isinstance(name, bytes) else name

    region_to_index = {}
    index_to_region = {}
    next_index = 1

    def _relabel(data, names):
        nonlocal next_index
        out = np.zeros_like(np.asarray(data, dtype=float))
        for orig_int in np.unique(data):
            if not np.isfinite(orig_int):
                continue
            orig_int = int(orig_int)
            if orig_int <= 0:        # background / medial wall
                continue
            if orig_int >= len(names):
                continue             # label without a name entry: leave as background
            region = _norm(names[orig_int])
            if region in ("", "Unknown"):
                continue
            if region not in region_to_index:
                region_to_index[region] = next_index
                index_to_region[next_index] = region
                next_index += 1
            out[data == orig_int] = region_to_index[region]
        return out

    lh_out = _relabel(lh_data, lh_names)
    rh_out = _relabel(rh_data, rh_names)
    atlas_data = np.concatenate([lh_out, rh_out]).astype(float)
    return atlas_data, index_to_region


def _visfatlas_label_token_to_region(token):
    """Map a .label filename token (e.g. 'CoS', 'hMT', 'v1d') to a region name.

    Face/body/character/place tokens gain a '-<category>' suffix; hMT and the
    retinotopic tokens (v1d..v3v) are their own region names.

    Args:
        token (str): The region token from MPM_<hemi>_<token>.label.

    Returns:
        str: Canonical region name (matches VISFATLAS_REGIONS).
    """
    if token in _VISFATLAS_TOKEN_CATEGORY:
        return f"{token}-{_VISFATLAS_TOKEN_CATEGORY[token]}"
    return token  # hMT, v1d..v3v


_FSAVERAGE_NATIVE_N = 163842  # vertices per hemisphere at fsaverage native density


def _load_visfatlas_label_probabilities(hemi, data_dir=None):
    """Read all MPM_<hemi>_*.label files into a native per-vertex prob vector.

    Files whose column-5 values contain integers (ROI codes > 1.0) rather than
    probabilities are corrupt and are skipped with a warning.

    Note: Three retinotopic .label files (lh v1v, v2v, v3d) store integer ROI
    codes instead of probabilities and are skipped (with a warning); those regions
    therefore have no probability data and read 0 in probability/thresholded output.

    Args:
        hemi (str): 'lh' or 'rh'.
        data_dir (str, optional): Atlas base dir (default: module DATA_DIR).

    Returns:
        tuple: (probs, region_verts)
            - probs: np.ndarray (163842,) float, per-vertex probability (0 elsewhere).
            - region_verts: dict {region_name: np.ndarray of native vertex indices}.
    """
    import warnings

    if data_dir is None:
        data_dir = DATA_DIR
    fs_dir = os.path.join(data_dir, "visfAtlas", "FreeSurfer")

    probs = np.zeros(_FSAVERAGE_NATIVE_N, dtype=float)
    region_verts = {}
    pattern = os.path.join(fs_dir, f"MPM_{hemi}_*.label")
    for fn in sorted(_glob.glob(pattern)):
        token = os.path.basename(fn)[len(f"MPM_{hemi}_"):-len(".label")]
        region = _visfatlas_label_token_to_region(token)
        arr = np.loadtxt(fn, skiprows=2)
        if arr.ndim == 1:
            arr = arr[None, :]
        vids = arr[:, 0].astype(int)
        vals = arr[:, 4].astype(float)
        if vals.size and np.nanmax(vals) > 1.0 + 1e-6:
            warnings.warn(
                f"Skipping visfAtlas label file with non-probability values: "
                f"{os.path.basename(fn)}"
            )
            continue
        probs[vids] = vals
        region_verts[region] = vids
    return probs, region_verts


def _visfatlas_label_coverage(annot_region_verts, label_region_verts):
    """Per-region Jaccard overlap between annot- and label-derived vertex sets.

    Args:
        annot_region_verts (dict): {region: vertex-index array} from the .annot.
        label_region_verts (dict): {region: vertex-index array} from the .label files.

    Returns:
        dict: {region: jaccard in [0,1]} over the union of region names.
    """
    cov = {}
    for region in set(annot_region_verts) | set(label_region_verts):
        a = set(np.asarray(annot_region_verts.get(region, [])).tolist())
        b = set(np.asarray(label_region_verts.get(region, [])).tolist())
        union = a | b
        cov[region] = (len(a & b) / len(union)) if union else 0.0
    return cov


_VISFATLAS_BARE_CATEGORIES = ("motion", "retinotopic")  # region == bare token


def _visfatlas_region_table(data_dir=None):
    """Derive visfAtlas region/category/token maps from the bundled FSL .xml.

    The volume .xml encodes every region as ``hemi_token_category``. This is the
    single source of truth for the region set, the region->category map, and the
    .label-filename token -> region map (the .annot name tables agree). The .xml
    contains one typo (``lh_IOS_haracters``) which is corrected here.

    Args:
        data_dir (str, optional): Atlas base dir (default: module DATA_DIR).

    Returns:
        dict with keys:
            region_to_category: {region_name: category}
            category_to_regions: {category: [region_name, ...]} (stable order)
            token_to_region: {label_token: region_name}
            regions: [region_name, ...] (unique, first-seen order)
    """
    if data_dir is None:
        data_dir = DATA_DIR
    xml_fn = os.path.join(
        data_dir, "visfAtlas", "nifti_volume", "visfAtlas_FSL.xml"
    )
    tree = ET.parse(xml_fn)

    region_to_category = {}
    token_to_region = {}
    regions = []
    for label in tree.iter("label"):
        _hemi, token, category = label.text.strip().split("_")
        if category == "haracters":          # source typo
            category = "characters"
        region = token if category in _VISFATLAS_BARE_CATEGORIES \
            else f"{token}-{category}"
        token_to_region[token] = region
        if region not in region_to_category:
            region_to_category[region] = category
            regions.append(region)

    category_to_regions = {}
    for region in regions:
        category_to_regions.setdefault(region_to_category[region], []).append(region)

    return {
        "region_to_category": region_to_category,
        "category_to_regions": category_to_regions,
        "token_to_region": token_to_region,
        "regions": regions,
    }


def _resample_metric_nearest(native_data, target_density, wb_hemi):
    """Resample a per-vertex metric array using nearest-neighbour (BARYCENTRIC -largest).

    Uses ``wb_command -metric-resample BARYCENTRIC -largest`` which picks the
    single nearest source vertex for each target vertex, preserving the exact
    set of input values without fabricating between-values via interpolation.
    This matches the behaviour of the .annot label path (which uses nearest).

    Args:
        native_data (np.ndarray): (163842,) float array at fsaverage native density.
        target_density (str): e.g. '10k'.
        wb_hemi (str): 'L' or 'R' (workbench convention).

    Returns:
        np.ndarray: Resampled (target_n_vertices,) float array.
    """
    import subprocess
    import tempfile
    from neuromaps.transforms import get_atlas_dir as _nm_atlas_dir
    from neuromaps.transforms import SURFFMT

    src_den = "164k"
    srcparams = dict(space="fsaverage", den=src_den, trg="", hemi=wb_hemi)
    trgparams = dict(space="fsaverage", den=target_density, trg="", hemi=wb_hemi)
    atlasdir = _nm_atlas_dir("fsaverage")
    src_sphere = atlasdir / SURFFMT.format(**srcparams)
    trg_sphere = atlasdir / SURFFMT.format(**trgparams)

    surf = nib.gifti.GiftiImage()
    surf.add_gifti_data_array(
        nib.gifti.GiftiDataArray(
            native_data.astype("float32"),
            intent="NIFTI_INTENT_SHAPE",
            datatype="NIFTI_TYPE_FLOAT32",
        )
    )

    with tempfile.NamedTemporaryFile(suffix=".func.gii", delete=False) as f:
        tmpinput = f.name
    with tempfile.NamedTemporaryFile(suffix=".func.gii", delete=False) as f:
        tmpoutput = f.name
    try:
        nib.save(surf, tmpinput)
        cmd = (
            f"wb_command -metric-resample {tmpinput} {src_sphere} {trg_sphere}"
            f" BARYCENTRIC {tmpoutput} -largest"
        )
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"wb_command -metric-resample failed: {result.stderr.strip()}"
            )
        return nib.load(tmpoutput).darrays[0].data.astype(float)
    finally:
        for p in (tmpinput, tmpoutput):
            try:
                os.unlink(p)
            except OSError:
                pass


def _load_visfatlas_surface_probabilities(target_density, data_dir):
    """Build a (2*target,) per-vertex probability array from the .label files.

    Each hemisphere's native (163842,) probability vector is resampled to
    ``target_density`` with nearest-neighbour resampling (preserves the discrete
    per-vertex probability values; matches the .annot label path), then concatenated
    LH-then-RH. Regions are disjoint, so a single per-vertex value is unambiguous.

    Args:
        target_density (str): e.g. '10k'.
        data_dir (str): Atlas base dir.

    Returns:
        tuple: (probs, region_verts_native)
            - probs: np.ndarray (2*target,) float probabilities.
            - region_verts_native: dict {region: native vertex-index array} (both hemis).
    """
    hemi_resampled = {}
    region_verts_native = {}
    for hemi, wb_hemi in (("lh", "L"), ("rh", "R")):
        native, region_verts = _load_visfatlas_label_probabilities(hemi, data_dir)
        region_verts_native.update(region_verts)
        hemi_resampled[hemi] = _resample_metric_nearest(
            native, target_density, wb_hemi
        )
    probs = np.concatenate([hemi_resampled["lh"], hemi_resampled["rh"]]).astype(float)
    return probs, region_verts_native


def _load_visfatlas_surface(
    target_density, data_dir, requested, aggregate,
    return_type="labels", prob_threshold=0.2,
):
    """Load visfAtlas surface data from FreeSurfer .annot files.

    Each hemisphere's .annot is labeled using its OWN name table (the two
    hemispheres are not symmetric: lh has pOTS/IOS-characters and no TOS-places;
    rh has TOS-places and no characters), then combined into a shared region space.
    """
    import nibabel as nib
    from neuromaps.images import annot_to_gifti
    from neuromaps.transforms import fsaverage_to_fsaverage

    hemis = {"left": ("l", "L"), "right": ("r", "R")}
    hemi_data = {}
    hemi_names = {}
    annot_region_verts = {}
    for hemi, (prefix, code) in hemis.items():
        annot_file = os.path.join(
            data_dir, "visfAtlas", "FreeSurfer", f"{prefix}h.visfAtlas.annot"
        )
        # Name table from the native annot (resampling preserves label integers).
        labels_arr, _, names = nib.freesurfer.read_annot(annot_file)
        names = [n.decode() if isinstance(n, bytes) else n for n in names]
        hemi_names[hemi] = names

        for i, nm in enumerate(names):
            if i == 0 or nm in ("", "Unknown"):
                continue
            annot_region_verts[nm] = np.where(labels_arr == i)[0]

        gifti = annot_to_gifti(parcellation=(annot_file,))[0]
        if target_density is not None:
            gifti = fsaverage_to_fsaverage(
                gifti, target_density=target_density, hemi=code, method="nearest"
            )[0]
        hemi_data[hemi] = gifti.darrays[0].data

    atlas_data, index_to_region = _combine_hemi_annot_labels(
        hemi_data["left"], hemi_names["left"],
        hemi_data["right"], hemi_names["right"],
    )

    label_atlas, label_df = _build_visfatlas_surface_output(
        atlas_data, index_to_region, requested, aggregate
    )

    if return_type == "labels":
        return label_atlas, label_df

    import warnings
    probs, label_region_verts = _load_visfatlas_surface_probabilities(
        target_density, data_dir
    )
    cov = _visfatlas_label_coverage(annot_region_verts, label_region_verts)
    low = {r: round(j, 3) for r, j in cov.items() if j < 0.95}
    if low:
        warnings.warn(
            f"visfAtlas .label vs .annot coverage below 0.95 for: {low}"
        )

    if return_type == "probabilities":
        probs = np.where(label_atlas > 0, probs, 0.0)
        return probs, label_df

    thresholded = label_atlas.copy()
    thresholded[probs < prob_threshold] = 0
    return thresholded, label_df


def _build_visfatlas_surface_output(
    atlas_data, index_to_region, requested, aggregate
):
    """Relabel a vertex array and build the matching labels DataFrame."""
    new_atlas = np.zeros_like(atlas_data)
    new_labels = []
    next_label = 1

    for orig_idx, region in index_to_region.items():
        if requested is not None and region not in requested:
            continue

        agg_label = _region_to_category(region) if aggregate else region

        # When aggregating, multiple regions map to one category; reuse the
        # parcel index already assigned to that category if present.
        existing = next(
            (lbl for lbl in new_labels if lbl["Aggregate Label"] == agg_label),
            None,
        )
        if existing is not None:
            parcel_index = existing["Parcel Index"]
            existing["Area Name"] = ", ".join(
                sorted(set(existing["Area Name"].split(", ")) | {region})
            )
        else:
            parcel_index = next_label
            next_label += 1
            new_labels.append(
                {
                    "Parcel Index": parcel_index,
                    "Aggregate Label": agg_label,
                    "Area Name": region,
                }
            )

        new_atlas[atlas_data == orig_idx] = parcel_index

    return new_atlas, pd.DataFrame(new_labels)


def _normalize_visfatlas_xml_name(raw):
    """Normalize an FSL .xml label into (hemisphere, canonical region name).

    The .xml uses hemisphere-prefixed, underscore-formatted names with a
    trailing category suffix on some regions and a typo on one
    ('lh_IOS_haracters'). This maps them onto the canonical surface-style
    names (e.g. 'mFus-faces', 'hMT', 'v1d').

    Args:
        raw (str): Raw label text from the .xml (e.g. 'lh_mFus_faces').

    Returns:
        tuple: (hemisphere, region) where hemisphere is 'lh' or 'rh'.
    """
    raw = raw.strip()
    hemi, _, rest = raw.partition("_")  # 'lh' / 'rh', remainder
    parts = rest.split("_")
    region_token = parts[0]
    category_token = parts[1] if len(parts) > 1 else ""

    # Fix the known typo in the source .xml.
    if category_token == "haracters":
        category_token = "characters"

    # hMT and retinotopic regions carry a category suffix the surface names
    # drop; the bare token (hMT, v1d, ...) is the canonical name.
    if category_token in ("motion", "retinotopic"):
        region = region_token
    else:
        region = f"{region_token}-{category_token}"

    return hemi, region


def _load_visfatlas_volume(nifti_fn, data_dir, requested, aggregate):
    """Load visfAtlas volume data from the MNI152 NIfTI file.

    Region/hemisphere assignments are read from the bundled FSL .xml rather
    than assumed positionally, because the volume is not a symmetric 17+17
    split (the right hemisphere lacks the character regions and adds the
    volume-only TOS-places).
    """
    vol_dir = os.path.join(data_dir, "visfAtlas", "nifti_volume")
    atlas = nib.load(os.path.join(vol_dir, "visfAtlas_MNI152_volume.nii.gz"))

    if nifti_fn is not None:
        atlas = resample_to_img(atlas, nifti_fn, interpolation="nearest")

    data = atlas.get_fdata()

    # FSL maxprob convention: .xml index i -> voxel value i + 1.
    tree = ET.parse(os.path.join(vol_dir, "visfAtlas_FSL.xml"))
    voxel_to_region = {}
    voxel_to_hemi = {}
    for label in tree.iter("label"):
        idx = int(label.attrib["index"])
        hemi, region = _normalize_visfatlas_xml_name(label.text)
        voxel_to_region[idx + 1] = region
        voxel_to_hemi[idx + 1] = hemi

    new_data = np.zeros_like(data)
    new_labels = []
    next_label = 1
    # Key: (agg_label, hemisphere) -> parcel index, so lh/rh stay distinct.
    key_to_index = {}

    for voxel_val in sorted(voxel_to_region):
        region = voxel_to_region[voxel_val]
        hemi = voxel_to_hemi[voxel_val]

        if requested is not None and region not in requested:
            continue

        agg_label = _region_to_category(region) if aggregate else region
        key = (agg_label, hemi)

        if key in key_to_index:
            parcel_index = key_to_index[key]
            existing = next(
                lbl for lbl in new_labels if lbl["Parcel Index"] == parcel_index
            )
            existing["Area Name"] = ", ".join(
                sorted(set(existing["Area Name"].split(", ")) | {region})
            )
        else:
            parcel_index = next_label
            next_label += 1
            key_to_index[key] = parcel_index
            new_labels.append(
                {
                    "Parcel Index": parcel_index,
                    "Aggregate Label": agg_label,
                    "Area Name": region,
                    "Hemisphere": hemi,
                }
            )

        new_data[data == voxel_val] = parcel_index

    atlas = nib.Nifti1Image(new_data, atlas.affine, atlas.header)
    return atlas, pd.DataFrame(new_labels)


# Atlas Manipulation Functions
def create_atlas_mask(
    atlas, labels, label_type="Aggregate Label", selected_labels=None
):
    """Create a mask volume/surface with only the selected labels.

    Args:
        atlas (array-like or Nifti1Image): Atlas data, either as array for surface or Nifti image for volume
        labels (pd.DataFrame): DataFrame containing label mappings with columns 'Aggregate Label' and 'Parcel Index'
        label_type (str): Column name in labels DataFrame to use for filtering
        selected_labels (list): List of label names to include in mask

    Returns:
        array-like or Nifti1Image: Binary mask with 1s for selected regions and 0s elsewhere
    """
    # Get indices for selected labels
    all_indices = []

    assert label_type in labels.columns, f"Label type {label_type} not found in labels"

    idx = [
        labels[labels[label_type] == label]["Parcel Index"].values
        for label in selected_labels
    ]
    idx = np.concatenate(idx)

    # Add indices for both hemispheres
    all_indices.extend(idx)
    all_indices.extend(idx + 1000)
    all_indices = np.array(all_indices)

    # Create binary mask
    if isinstance(atlas, nib.Nifti1Image):
        # For volume atlas
        atlas_data = atlas.get_fdata()
        mask = np.isin(atlas_data, all_indices).astype(float)
        mask = nib.Nifti1Image(mask, atlas.affine, atlas.header)
    else:
        # For surface atlas
        mask = np.isin(atlas, all_indices).astype(float)

    return mask


def data_to_parcel(
    data, atlas, labels, mask=None, coverage_threshold=0.5, average_parcel=True
):
    """Convert voxel-wise/vertex-wise data to parcels using an atlas.

    Args:
        data (array-like): Data to convert to parcels (1D array for both surface and volume)
        atlas (array-like): Atlas data with parcel indices (1D array for surface, 3D for volume)
        labels (array-like): Label names corresponding to parcel indices
        mask (array-like, optional): Binary mask to restrict analysis
        coverage_threshold (float): Minimum proportion of voxels/vertices needed in a parcel
        average_parcel (bool): Whether to average values within parcels

    Returns:
        pd.DataFrame: DataFrame with parcel-wise data and metadata
    """
    # Convert volume atlas to 1D if needed
    if len(atlas.shape) > 1:
        atlas = atlas.reshape(-1)

    unique_labels = np.unique(labels)
    parcel_data = []

    for label in unique_labels:
        # Get vertices/voxels for this parcel
        parcel_mask = (atlas == label) | (
            atlas == (label + 1000)
        )  # Account for both hemispheres

        # If mask is provided, only include voxels/vertices that are in the mask
        if mask is not None:

            # Mask the mask image by the parcel and calculate coverage
            mask_parcel = mask[parcel_mask]
            coverage = np.sum(mask_parcel) / len(mask_parcel)

            # Find the intersection of the parcel mask and the mask
            parcel_mask = np.logical_and(parcel_mask, mask)
            parcel_values = data[parcel_mask]
        else:
            parcel_values = data[parcel_mask]
            coverage = 1

        if coverage >= coverage_threshold and len(parcel_values) > 0:
            if average_parcel:
                value = np.nanmean(parcel_values)
            else:
                value = parcel_values

            parcel_data.append({"label": label, "value": value, "coverage": coverage})

    return pd.DataFrame(parcel_data)


def get_surface_coordinates(target_density="10k", surface="pial"):
    """Load fsaverage vertex coordinates for both hemispheres concatenated (LH then RH).

    Args:
        target_density (str): Surface density. One of '3k', '10k', '41k', '164k'. Default '10k'.
        surface (str): Surface geometry to load. Available: 'white', 'pial', 'inflated',
            'sphere', 'medial', 'sulc', 'vaavg'. Default 'pial' (anatomically correct
            coordinates; 'inflated' distorts spatial positions for visualization).

    Returns:
        numpy.ndarray: shape (n_total_verts, 3) in RAS space.
            Column 0 = X (left–right), Column 1 = Y (posterior–anterior),
            Column 2 = Z (inferior–superior). Negative Y = posterior, positive Y = anterior.
            For 10k density: shape is (20484, 3).
    """
    from neuromaps.datasets import fetch_fsaverage

    surfaces = fetch_fsaverage(density=target_density)
    if surface not in surfaces:
        raise ValueError(
            f"Surface '{surface}' not found. Available: {list(surfaces.keys())}"
        )
    lh_coords = nib.load(surfaces[surface][0]).darrays[0].data  # (n_verts_lh, 3)
    rh_coords = nib.load(surfaces[surface][1]).darrays[0].data  # (n_verts_rh, 3)
    return np.concatenate([lh_coords, rh_coords], axis=0)


def get_seed_vertices_from_atlas(
    atlas_arr,
    labels_df,
    region_name,
    hemi="lh",
    mode="all",
    target_density="10k",
    surface="pial",
):
    """Return per-hemisphere vertex indices (0-indexed) for a named atlas region.

    Converts a region name to vertex indices suitable for passing to
    compute_geodesic_distance. The full atlas array (LH then RH) is split at the
    midpoint, and indices are returned relative to the specified hemisphere half.

    Note: atlas arrays and coordinate arrays are always co-indexed (both loaded from
    the same surface file), so index lookup is correct regardless of vertex ordering.
    The LH/RH split at n_hemi = len(atlas)//2 is safe because all tommy_utils atlas
    loaders concatenate LH-then-RH at this same boundary.

    Args:
        atlas_arr (np.ndarray): Shape (n_lh + n_rh,). Full bilateral atlas (LH then RH).
        labels_df (pd.DataFrame): Must have 'Aggregate Label' and 'Parcel Index' columns.
        region_name (str): Value to match in 'Aggregate Label' (e.g. 'early').
        hemi (str): 'lh' or 'rh'.
        mode (str): How to select the seed vertex. Options:
            'all'       — return all parcel vertices (default, original behavior).
            'posterior' — single vertex with most negative Y coordinate.
            'anterior'  — single vertex with most positive Y coordinate.
            'inferior'  — single vertex with most negative Z coordinate.
            'superior'  — single vertex with most positive Z coordinate.
            'lateral'   — single vertex with largest |X| (handles LH/RH sign flip).
            'medial'    — single vertex with smallest |X|.
            'centroid'  — single vertex nearest to the parcel's mean 3-D position.
        target_density (str): fsaverage density used to load surface coordinates when
            mode != 'all'. Default '10k'.
        surface (str): Surface geometry for coordinates. Default 'pial'.

    Returns:
        np.ndarray: 0-indexed vertex indices within the specified hemisphere half.
            Length > 1 for mode='all'; length 1 for all other modes.
    """
    _VALID_MODES = {
        "all", "posterior", "anterior", "inferior",
        "superior", "lateral", "medial", "centroid",
    }
    if mode not in _VALID_MODES:
        raise ValueError(f"mode={mode!r} not recognised. Choose from {sorted(_VALID_MODES)}")

    # Look up the parcel index for the requested region name
    row = labels_df[labels_df["Aggregate Label"] == region_name]
    if len(row) == 0:
        raise ValueError(
            f"Region '{region_name}' not found. "
            f"Available: {labels_df['Aggregate Label'].tolist()}"
        )
    parcel_idx = int(row["Parcel Index"].iloc[0])

    # Slice to the correct hemisphere half (atlas is always LH-then-RH)
    n_hemi = atlas_arr.shape[0] // 2
    hemi_atlas = atlas_arr[:n_hemi] if hemi == "lh" else atlas_arr[n_hemi:]

    # Account for bilateral label convention (LH=label, RH=label+1000)
    mask = (hemi_atlas == parcel_idx) | (hemi_atlas == parcel_idx + 1000)
    all_verts = np.where(mask)[0]

    if mode == "all" or len(all_verts) == 0:
        return all_verts

    # Load hemisphere surface coordinates for single-vertex selection
    from neuromaps.datasets import fetch_fsaverage

    surfaces = fetch_fsaverage(density=target_density)
    hemi_idx = 0 if hemi == "lh" else 1
    surf_img = nib.load(surfaces[surface][hemi_idx])
    coords = surf_img.darrays[0].data  # (n_verts, 3): X, Y, Z in mm

    parcel_coords = coords[all_verts]  # (n_parcel_verts, 3)

    if mode == "posterior":
        chosen = np.argmin(parcel_coords[:, 1])   # most negative Y
    elif mode == "anterior":
        chosen = np.argmax(parcel_coords[:, 1])   # most positive Y
    elif mode == "inferior":
        chosen = np.argmin(parcel_coords[:, 2])   # most negative Z
    elif mode == "superior":
        chosen = np.argmax(parcel_coords[:, 2])   # most positive Z
    elif mode == "lateral":
        chosen = np.argmax(np.abs(parcel_coords[:, 0]))   # largest |X|
    elif mode == "medial":
        chosen = np.argmin(np.abs(parcel_coords[:, 0]))   # smallest |X|
    elif mode == "centroid":
        centroid = parcel_coords.mean(axis=0)
        chosen = np.argmin(np.linalg.norm(parcel_coords - centroid, axis=1))

    return all_verts[chosen : chosen + 1]  # return as length-1 array


def _dist_calc(surf, cortex, source_nodes):
    """Compute geodesic distances from source_nodes along a cortical surface.

    Re-implements surfdist.analysis.dist_calc using plain numpy + gdist directly,
    removing the surfdist/numba dependency. Approach adapted from:
    https://github.com/NeuroanatomyAndConnectivity/surfdist

    Args:
        surf: (coords, triangles) tuple — full-hemisphere surface mesh.
        cortex: 1-D int array — cortical vertex indices (medial wall excluded).
        source_nodes: 1-D int32 array — seed vertex indices (into full hemisphere).

    Returns:
        np.ndarray shape (n_verts_hemi,): geodesic distances in mm.
            Medial wall vertices = 0.0.
    """
    try:
        import gdist as _gdist
    except ImportError:
        raise ImportError("gdist is required. Install with: pip install gdist")

    vertices, triangles = surf

    # Keep only cortex vertices
    cortex_vertices = vertices[cortex].astype(np.float64)

    # Keep only triangles whose all 3 nodes are within cortex
    in_cortex = np.zeros(len(vertices), dtype=bool)
    in_cortex[cortex] = True
    tri_mask = np.all(in_cortex[triangles], axis=1)
    cortex_triangles_old = triangles[tri_mask].astype(np.int32)

    # Reindex triangle vertices to cortex-local indices
    remap = np.zeros(len(vertices), dtype=np.int32)
    remap[cortex] = np.arange(len(cortex), dtype=np.int32)
    cortex_triangles = remap[cortex_triangles_old]

    # Translate source nodes to cortex-local indices
    src_local = np.where(np.isin(cortex, source_nodes))[0].astype(np.int32)

    # Compute geodesic distances (in cortex-local space)
    data = _gdist.compute_gdist(
        cortex_vertices, cortex_triangles, source_indices=src_local
    )

    # Map back to full hemisphere (medial wall = 0.0)
    dist_full = np.zeros(len(vertices), dtype=np.float64)
    dist_full[cortex] = data
    return dist_full


def compute_geodesic_distance(
    seed_indices, hemi="lh", target_density="10k", surface="pial"
):
    """Compute exact geodesic distance from seed vertices along one cortical hemisphere.

    Only cortical (non-medial-wall) vertices are traversed; medial wall vertices
    receive 0.0 in the output. Call twice (once per hemisphere) and concatenate
    for bilateral distance arrays.

    Uses fetch_fsaverage (already available in this module) to load the surface mesh
    (vertices + triangles) and the cortical mask from the 'medial' surface key
    (1 = cortex, 0 = medial wall).

    Args:
        seed_indices (array-like): 0-indexed vertex indices within the hemisphere,
            as returned by get_seed_vertices_from_atlas.
        hemi (str): 'lh' or 'rh'.
        target_density (str): fsaverage density — '3k', '10k', '41k', '164k'. Default '10k'.
        surface (str): Surface geometry for mesh coordinates. Default 'pial'.

    Returns:
        np.ndarray: Shape (n_verts_hemi,). Geodesic distances in mm from the seed.
            Medial wall vertices have value 0.0.

    Raises:
        ImportError: If gdist is not installed.
    """
    from neuromaps.datasets import fetch_fsaverage

    # Load the hemisphere's surface mesh; fetch_fsaverage returns key -> (lh_path, rh_path)
    surfaces = fetch_fsaverage(density=target_density)
    hemi_idx = 0 if hemi == "lh" else 1

    surf_img = nib.load(surfaces[surface][hemi_idx])
    coords = surf_img.darrays[0].data.astype(np.float64)  # (n_verts, 3)
    triangles = surf_img.darrays[1].data.astype(np.int32)  # (n_faces, 3)

    # Cortical mask: 'medial' surface encodes 1=cortex, 0=medial wall
    cortex_nodes = np.where(
        nib.load(surfaces["medial"][hemi_idx]).darrays[0].data == 1
    )[0]

    return _dist_calc(
        (coords, triangles), cortex_nodes, np.array(seed_indices, dtype=np.int32)
    )  # shape (n_verts_hemi,)


def create_voronoi_zones(
    atlas, labels, zone_seeds_per_label, target_density="10k", surface="pial"
):
    """Assign parcel vertices to spatially contiguous Voronoi zones on the cortical surface.

    For each parcel, computes geodesic distance from each provided zone seed to all
    parcel vertices, then assigns each vertex to its nearest seed. This produces
    spatially contiguous zones (Voronoi cells on the surface mesh) that respect
    cortical topology — unlike distance-ring binning, zones cannot span disconnected
    regions of cortex.

    Zone IDs are arbitrary integers (0..n_seeds-1 per parcel) with no inherent
    ordering. Use create_geodesic_bins to get distance-ordered bins.

    Args:
        atlas (np.ndarray): Shape (n_lh + n_rh,). Full bilateral atlas array.
        labels (array-like): Parcel indices to process.
        zone_seeds_per_label (dict): parcel_label -> array of absolute vertex indices
            (into the full LH+RH atlas array) to use as Voronoi seeds for that parcel.
        target_density (str): fsaverage density. Default '10k'.
        surface (str): Surface geometry for mesh coordinates. Default 'pial'.

    Returns:
        dict: parcel_label -> (vertex_indices, zone_id_array)
            vertex_indices: absolute indices into the full (LH+RH) atlas array
            zone_id_array: int array of shape (n_verts_in_parcel,);
                zone ID (0..n_seeds-1) per vertex; -1 for medial wall vertices
    """
    from neuromaps.datasets import fetch_fsaverage

    # Load both hemisphere meshes once upfront — reused for every parcel
    surfaces = fetch_fsaverage(density=target_density)
    n_hemi = atlas.shape[0] // 2  # LH/RH boundary in the concatenated atlas

    def _load_mesh(hemi_idx):
        """Return (coords, triangles, cortex_nodes) for one hemisphere."""
        img = nib.load(surfaces[surface][hemi_idx])
        cort = np.where(nib.load(surfaces["medial"][hemi_idx]).darrays[0].data == 1)[0]
        return (
            img.darrays[0].data.astype(np.float64),  # (n_verts, 3)
            img.darrays[1].data.astype(np.int32),  # (n_faces, 3)
            cort,
        )  # cortical vertex indices

    lh_mesh = _load_mesh(0)
    rh_mesh = _load_mesh(1)

    zone_assignments = {}

    for label in tqdm(np.unique(labels), desc="Computing Voronoi zones", unit="parcel"):
        # Collect all parcel vertices — bilateral convention: label and label+1000
        parcel_mask = (atlas == label) | (atlas == label + 1000)
        region_idx = np.where(parcel_mask)[0]
        if len(region_idx) == 0 or label not in zone_seeds_per_label:
            continue

        seeds = np.asarray(zone_seeds_per_label[label])
        n_seeds = len(seeds)

        # zone_dists[k, i] = geodesic distance from seed k to parcel vertex i
        zone_dists = np.full((n_seeds, len(region_idx)), np.inf)

        for k, seed_abs in enumerate(seeds):
            # Determine which hemisphere this seed lives on
            hemi_idx = 0 if seed_abs < n_hemi else 1
            offset = n_hemi if hemi_idx == 1 else 0
            seed_local = int(seed_abs - offset)
            coords, triangles, cortex_nodes = lh_mesh if hemi_idx == 0 else rh_mesh

            # Compute geodesic distances from this seed to all vertices on its hemisphere
            d = _dist_calc(
                (coords, triangles),
                cortex_nodes,
                np.array([seed_local], dtype=np.int32),
            )

            # Copy distances into zone_dists for parcel vertices on the same hemisphere
            for i, abs_idx in enumerate(region_idx):
                same_hemi = (abs_idx < n_hemi) if hemi_idx == 0 else (abs_idx >= n_hemi)
                if same_hemi:
                    zone_dists[k, i] = d[int(abs_idx - offset)]

        # Voronoi: each vertex → nearest seed
        # Medial wall vertices (all-inf column) get zone_id = -1
        has_finite = np.any(np.isfinite(zone_dists), axis=0)
        zone_ids = np.where(has_finite, np.argmin(zone_dists, axis=0), -1).astype(int)

        zone_assignments[label] = (region_idx, zone_ids)

    return zone_assignments


def recommend_n_nodes_per_bin(atlas, labels, distances, target_n_bins=5, percentile=50):
    """Return n_nodes_per_bin that achieves ~target_n_bins bins for a typical parcel.

    Computes the number of valid (non-medial-wall) vertices per parcel and returns
    the n_nodes_per_bin value that would yield target_n_bins bins for the parcel at
    the given percentile of the size distribution.

    Useful for choosing n_nodes_per_bin so that differently-sized parcels all produce
    approximately the same number of bins, rather than having small parcels collapse
    to 1 bin.

    Args:
        atlas (np.ndarray): Shape (n_lh + n_rh,). Full bilateral atlas array.
        labels (array-like): Parcel indices to consider.
        distances (np.ndarray): Shape (n_lh + n_rh,). Per-vertex geodesic distances.
            Medial wall = np.inf (excluded from count).
        target_n_bins (int): Desired number of bins. Default 5.
        percentile (float): Percentile of the parcel size distribution to target.
            50 = median parcel. Use lower values (e.g. 25) to ensure even the
            smallest parcels get target_n_bins bins. Default 50.

    Returns:
        int: Recommended n_nodes_per_bin value.
    """
    distances = np.asarray(distances, dtype=float)
    counts = []
    for label in np.unique(labels):
        parcel_mask = (atlas == label) | (atlas == label + 1000)
        region_idx = np.where(parcel_mask)[0]
        if len(region_idx) == 0:
            continue
        n_valid = int(np.sum(np.isfinite(distances[region_idx])))
        if n_valid > 0:
            counts.append(n_valid)
    if not counts:
        return target_n_bins
    target_count = float(np.percentile(counts, percentile))
    return max(1, int(target_count // target_n_bins))


def _create_radial_bins(
    atlas,
    unique_labels,
    n_bins=5,
    n_nodes_per_bin=None,
    label_groups=None,
    target_density="10k",
    surface="pial",
):
    """Bin parcel vertices into equal angular sectors around the parcel centroid.

    Internal helper called by create_geodesic_bins when bin_mode='radial'.
    Bins are defined by dividing [0, 2π) into n_bins equal sectors based on the
    angle each vertex makes relative to the parcel centroid in a local tangent plane.
    This produces stripe-like patterns across a parcel rather than concentric rings.

    Args:
        atlas (np.ndarray): Shape (n_lh + n_rh,). Full bilateral atlas.
        unique_labels (array-like): Unique parcel indices to process.
        n_bins (int): Number of angular sectors. Default 5.
        n_nodes_per_bin (int or None): If set, n_bins = max(1, n_verts // n_nodes_per_bin).
        label_groups (dict or None): group_name -> list[int] for cross-parcel pooling.
        target_density (str): fsaverage surface density. Default '10k'.
        surface (str): Surface geometry. Default 'pial'.

    Returns:
        tuple: (bin_assignments, bin_centers) — same contract as create_geodesic_bins.
            bin_centers contains mean angle (radians) per sector.
    """
    from neuromaps.datasets import fetch_fsaverage

    surfaces = fetch_fsaverage(density=target_density)
    n_hemi = atlas.shape[0] // 2

    # Load both hemisphere coordinates once
    def _load_coords(hemi_idx):
        img = nib.load(surfaces[surface][hemi_idx])
        return img.darrays[0].data  # (n_verts, 3)

    lh_coords = _load_coords(0)
    rh_coords = _load_coords(1)

    # Full bilateral coordinate array aligned with the atlas
    all_coords = np.vstack([lh_coords, rh_coords])

    # Build group membership lookup
    label_to_group = {}
    if label_groups is not None:
        for group_name, group_labels in label_groups.items():
            for lbl in group_labels:
                label_to_group[int(lbl)] = group_name

    # Accumulate group region indices
    group_region_idx = {}
    ungrouped = []
    for label in unique_labels:
        parcel_mask = (atlas == label) | (atlas == label + 1000)
        region_idx = np.where(parcel_mask)[0]
        if len(region_idx) == 0:
            continue
        group_name = label_to_group.get(int(label))
        if group_name is not None:
            existing = group_region_idx.get(group_name, np.array([], dtype=int))
            group_region_idx[group_name] = np.concatenate([existing, region_idx])
        else:
            ungrouped.append((label, region_idx))

    def _radial_for_region(key, region_idx):
        """Compute radial bins for one parcel or group."""
        coords = all_coords[region_idx]  # (n, 3)

        k_bins = (
            max(1, len(region_idx) // n_nodes_per_bin)
            if n_nodes_per_bin is not None
            else n_bins
        )

        # Centroid and displacement vectors
        centroid = coords.mean(axis=0)
        disp = coords - centroid  # (n, 3)

        # Local tangent plane: build two orthonormal basis vectors in the plane
        # perpendicular to the mean outward normal (estimated via SVD of displacements).
        _, _, Vt = np.linalg.svd(disp, full_matrices=False)
        # Vt rows are principal components; last row is most-normal direction
        normal = Vt[-1]  # (3,) — approximate surface normal at centroid

        # Choose two arbitrary axes in the tangent plane
        # Use the first two principal components of the displacement cloud
        axis1 = Vt[0]  # (3,) largest variation direction
        axis2 = Vt[1]  # (3,) second variation direction

        # Project displacements onto tangent plane
        u = disp @ axis1  # (n,)
        v = disp @ axis2  # (n,)

        # Compute angle in [0, 2π)
        angles = np.arctan2(v, u) % (2 * np.pi)

        # Assign to equal angular sectors
        sector_width = 2 * np.pi / k_bins
        bins = (angles / sector_width).astype(int)
        bins = np.clip(bins, 0, k_bins - 1)

        # Bin centers = mean angle per sector
        centers = np.array(
            [
                float(np.mean(angles[bins == b])) if np.any(bins == b) else float(b * sector_width + sector_width / 2)
                for b in range(k_bins)
            ]
        )

        return (region_idx, bins), centers

    bin_assignments = {}
    bin_centers = {}

    for label, region_idx in ungrouped:
        (ri, bins), centers = _radial_for_region(label, region_idx)
        bin_assignments[label] = (ri, bins)
        bin_centers[label] = centers

    for group_name, region_idx in group_region_idx.items():
        (ri, bins), centers = _radial_for_region(group_name, region_idx)
        bin_assignments[group_name] = (ri, bins)
        bin_centers[group_name] = centers

    return bin_assignments, bin_centers


def create_geodesic_bins(
    atlas,
    labels,
    distances,
    n_bins=5,
    n_nodes_per_bin=None,
    label_groups=None,
    bin_mode="geodesic",
    target_density="10k",
    surface="pial",
):
    """Bin parcel vertices into spatially contiguous zones.

    Two binning strategies are available via bin_mode:

    **geodesic** (default): bins are ordered by distance from a global seed region.
      Combines create_voronoi_zones (spatial contiguity) with geodesic distance ordering.
      Algorithm (per parcel/group):
        1. Sort valid (non-inf) parcel vertices by dist_from_seed, per hemisphere.
        2. Select the median vertex of each equal-size distance bucket as the zone seed —
           independently for LH and RH so each hemisphere always has local seeds.
        3. Call create_voronoi_zones with all seeds → spatially contiguous zone IDs.
        4. Sort zones by mean dist_from_seed → rename to bin indices 0..k_bins_eff-1.
           k_bins_eff is clamped to prevent empty bins.

    **radial**: bins are angular sectors (stripes) around the parcel centroid, independent
      of the global seed. Useful for visualising spatial patterns across a region rather
      than along a gradient.
      Algorithm (per parcel/group):
        1. Load hemisphere surface coordinates; compute each parcel vertex's displacement
           from the parcel centroid.
        2. Project displacements onto a local tangent plane (orthogonal to the centroid
           normal estimated from the mean displacement direction).
        3. Compute angle in [0, 2π); assign to one of n_bins equal angular sectors.
           bin_centers for radial mode contains the mean angle (radians) per sector.

    Args:
        atlas (np.ndarray): Shape (n_lh + n_rh,). Full bilateral atlas array.
        labels (array-like): Parcel indices to process.
        distances (np.ndarray): Shape (n_lh + n_rh,). Per-vertex geodesic distances
            from a global seed region. Medial wall = np.inf.
            Only used when bin_mode='geodesic'.
        n_bins (int): Bins per parcel. Default 5. Ignored when n_nodes_per_bin is set.
        n_nodes_per_bin (int or None): If set, n_bins is computed per parcel/group as
            max(1, n_valid_vertices // n_nodes_per_bin). Default None.
        label_groups (dict or None): Optional group_name -> list[int] for cross-parcel
            pooling (e.g. {'MD': [8, ..., 27]}). Default None.
        bin_mode (str): 'geodesic' (default) or 'radial'. See above.
        target_density (str): fsaverage density. Default '10k'.
        surface (str): Surface geometry. Default 'pial'.

    Returns:
        tuple: (bin_assignments, bin_centers)
            bin_assignments (dict): key -> (vertex_indices, bin_array)
                key is int label (ungrouped) or str group name (grouped).
                bin_array: int array (0..n_bins_eff-1) per vertex; -1 for medial wall.
            bin_centers (dict): key -> np.ndarray shape (n_bins_eff,)
                geodesic: mean geodesic distance (mm) per bin.
                radial: mean angle (radians in [0, 2π)) per sector.
    """
    if bin_mode not in ("geodesic", "radial"):
        raise ValueError(f"bin_mode must be 'geodesic' or 'radial', got {bin_mode!r}")

    distances = np.asarray(distances, dtype=float)
    unique_labels = np.unique(labels)

    # --- Radial (angular sector) binning — early return, no Voronoi needed ---
    if bin_mode == "radial":
        return _create_radial_bins(
            atlas,
            unique_labels,
            n_bins=n_bins,
            n_nodes_per_bin=n_nodes_per_bin,
            label_groups=label_groups,
            target_density=target_density,
            surface=surface,
        )
    n_hemi = atlas.shape[0] // 2  # LH/RH split index in the concatenated atlas

    def _pick_seeds(valid_idx, k_bins):
        """Pick k_bins seeds from valid_idx (already sorted by distance)."""
        if len(valid_idx) == 0:
            return np.array([], dtype=int)
        if len(valid_idx) < k_bins:
            return valid_idx[:1]
        bucket_size = len(valid_idx) // k_bins
        return np.array(
            [valid_idx[k * bucket_size + bucket_size // 2] for k in range(k_bins)]
        )

    def _zones_to_bins(region_idx, zone_ids, n_zones, k_bins):
        """Map Voronoi zone IDs to ordered bin indices 0..k_bins_eff-1.

        Sorts all zones by mean geodesic distance, then splits into k_bins_eff
        equal groups where k_bins_eff = min(k_bins, n_finite_zones). This guarantees
        monotonically increasing bin centers and no empty bins.

        Returns:
            bins (np.ndarray): bin index per entry in region_idx; -1 for medial wall
            centers (np.ndarray): mean geodesic distance per bin (length k_bins_eff)
            k_bins_eff (int): actual number of bins produced
        """
        region_dist = distances[region_idx]
        valid_mask = np.isfinite(region_dist)

        zone_mean_dist = np.array(
            [
                (
                    np.mean(region_dist[(zone_ids == k) & valid_mask])
                    if np.any((zone_ids == k) & valid_mask)
                    else np.inf
                )
                for k in range(n_zones)
            ]
        )

        # Sort finite zones by mean distance, then split into k_bins_eff groups.
        # Clamp k_bins_eff to n_finite_zones to prevent empty bins.
        finite_sorted = sorted(
            [z for z in range(n_zones) if np.isfinite(zone_mean_dist[z])],
            key=lambda z: zone_mean_dist[z],
        )
        n_finite = len(finite_sorted)
        k_bins_eff = min(k_bins, n_finite) if n_finite > 0 else 1

        zone_to_bin = {}
        for rank, z in enumerate(finite_sorted):
            zone_to_bin[z] = min(int(rank * k_bins_eff // max(n_finite, 1)), k_bins_eff - 1)
        for z in range(n_zones):
            zone_to_bin.setdefault(z, -1)

        bins = np.where(
            zone_ids >= 0,
            np.vectorize(lambda z: zone_to_bin.get(z, -1))(zone_ids),
            -1,
        ).astype(int)

        centers = np.array(
            [
                float(np.mean(region_dist[(bins == b) & valid_mask]))
                for b in range(k_bins_eff)
            ]
        )
        return bins, centers, k_bins_eff

    # --- Build group membership lookup ---
    # label_to_group: parcel_label (int) -> group_name (str)
    label_to_group = {}
    if label_groups is not None:
        for group_name, group_labels in label_groups.items():
            for lbl in group_labels:
                label_to_group[int(lbl)] = group_name

    # --- Step 1: Select representative zone seeds per parcel/group ---
    # Seeds are chosen independently per hemisphere so that each hemisphere
    # always has local seeds and RH vertices are never left without assignment.
    zone_seeds_per_key = {}   # key (int label or str group) -> seed array
    n_bins_per_key = {}        # key -> k_bins (before clamping)
    # For groups, accumulate vertex indices across all member labels
    group_region_idx = {}     # group_name -> concatenated region_idx

    for label in tqdm(unique_labels, desc="Selecting bin seeds", unit="parcel"):
        parcel_mask = (atlas == label) | (atlas == label + 1000)
        region_idx = np.where(parcel_mask)[0]
        if len(region_idx) == 0:
            continue

        group_name = label_to_group.get(int(label))
        if group_name is not None:
            # Accumulate for group processing below
            existing = group_region_idx.get(group_name, np.array([], dtype=int))
            group_region_idx[group_name] = np.concatenate([existing, region_idx])
            continue

        # Ungrouped parcel: process individually
        region_dist = distances[region_idx]
        valid_idx = region_idx[np.isfinite(region_dist)]
        if len(valid_idx) == 0:
            continue

        if n_nodes_per_bin is not None:
            k_bins = max(1, len(valid_idx) // n_nodes_per_bin)
        else:
            k_bins = n_bins

        valid_lh = valid_idx[valid_idx < n_hemi]
        valid_rh = valid_idx[valid_idx >= n_hemi]
        valid_lh_sorted = valid_lh[np.argsort(distances[valid_lh])] if len(valid_lh) else valid_lh
        valid_rh_sorted = valid_rh[np.argsort(distances[valid_rh])] if len(valid_rh) else valid_rh

        seeds = np.concatenate([
            _pick_seeds(valid_lh_sorted, k_bins),
            _pick_seeds(valid_rh_sorted, k_bins),
        ])
        zone_seeds_per_key[label] = seeds
        n_bins_per_key[label] = k_bins

    # Process groups: pool all member vertices, pick seeds from pooled set
    for group_name, region_idx in group_region_idx.items():
        region_dist = distances[region_idx]
        valid_idx = region_idx[np.isfinite(region_dist)]
        if len(valid_idx) == 0:
            continue

        if n_nodes_per_bin is not None:
            k_bins = max(1, len(valid_idx) // n_nodes_per_bin)
        else:
            k_bins = n_bins

        valid_lh = valid_idx[valid_idx < n_hemi]
        valid_rh = valid_idx[valid_idx >= n_hemi]
        valid_lh_sorted = valid_lh[np.argsort(distances[valid_lh])] if len(valid_lh) else valid_lh
        valid_rh_sorted = valid_rh[np.argsort(distances[valid_rh])] if len(valid_rh) else valid_rh

        seeds = np.concatenate([
            _pick_seeds(valid_lh_sorted, k_bins),
            _pick_seeds(valid_rh_sorted, k_bins),
        ])
        zone_seeds_per_key[group_name] = seeds
        n_bins_per_key[group_name] = k_bins

    # --- Step 2: Assign vertices to spatially contiguous Voronoi zones ---
    # create_voronoi_zones expects integer label keys; run ungrouped and grouped separately.
    ungrouped_keys = [k for k in zone_seeds_per_key if isinstance(k, (int, np.integer))]
    grouped_keys = [k for k in zone_seeds_per_key if isinstance(k, str)]

    # For ungrouped: pass the atlas + label int keys directly
    zone_assignments_ug = create_voronoi_zones(
        atlas,
        ungrouped_keys,
        {k: zone_seeds_per_key[k] for k in ungrouped_keys},
        target_density=target_density,
        surface=surface,
    ) if ungrouped_keys else {}

    # For groups: build a temporary single-label atlas to reuse create_voronoi_zones
    zone_assignments_gr = {}
    for group_name in grouped_keys:
        # Build a temporary atlas where all group members share label=1
        temp_atlas = np.zeros_like(atlas)
        region_idx = group_region_idx[group_name]
        temp_atlas[region_idx] = 1
        result = create_voronoi_zones(
            temp_atlas,
            [1],
            {1: zone_seeds_per_key[group_name]},
            target_density=target_density,
            surface=surface,
        )
        if 1 in result:
            zone_assignments_gr[group_name] = result[1]

    # --- Step 3: Order zone IDs by mean geodesic distance → final bin indices ---
    bin_assignments = {}
    bin_centers = {}

    for key in tqdm(ungrouped_keys, desc="Ordering bins", unit="parcel"):
        if key not in zone_assignments_ug:
            continue
        k_bins = n_bins_per_key[key]
        parcel_mask = (atlas == key) | (atlas == key + 1000)
        region_idx = np.where(parcel_mask)[0]
        _, zone_ids = zone_assignments_ug[key]
        n_zones = len(zone_seeds_per_key[key])
        bins, centers, _ = _zones_to_bins(region_idx, zone_ids, n_zones, k_bins)
        bin_assignments[key] = (region_idx, bins)
        bin_centers[key] = centers

    for group_name in tqdm(grouped_keys, desc="Ordering group bins", unit="group"):
        if group_name not in zone_assignments_gr:
            continue
        k_bins = n_bins_per_key[group_name]
        region_idx = group_region_idx[group_name]
        _, zone_ids = zone_assignments_gr[group_name]
        n_zones = len(zone_seeds_per_key[group_name])
        bins, centers, _ = _zones_to_bins(region_idx, zone_ids, n_zones, k_bins)
        bin_assignments[group_name] = (region_idx, bins)
        bin_centers[group_name] = centers

    return bin_assignments, bin_centers


def recommend_n_nodes_per_bin(atlas, labels, distances, target_n_bins=5, percentile=50):
    """Return n_nodes_per_bin so the N-th percentile parcel gets ~target_n_bins bins.

    Args:
        atlas (np.ndarray): Shape (n_verts,). Atlas parcel index array.
        labels (array-like): Parcel indices to consider.
        distances (np.ndarray): Per-vertex geodesic distances (inf = medial wall).
        target_n_bins (int): Desired number of bins for the target-percentile parcel. Default 5.
        percentile (float): Which parcel size percentile to target. Default 50 (median).

    Returns:
        int: Recommended n_nodes_per_bin value.
    """
    sizes = []
    for label in np.unique(labels):
        parcel_mask = (atlas == label) | (atlas == label + 1000)
        region_idx = np.where(parcel_mask)[0]
        n_valid = int(np.sum(np.isfinite(distances[region_idx])))
        if n_valid > 0:
            sizes.append(n_valid)
    if not sizes:
        return 1
    median_size = int(np.percentile(sizes, percentile))
    return max(1, median_size // target_n_bins)


def data_to_parcel_geodesic(
    data,
    atlas,
    labels,
    distances,
    n_bins=5,
    n_nodes_per_bin=None,
    label_groups=None,
    target_density="10k",
    surface="pial",
    mask=None,
    coverage_threshold=0.5,
    bin_assignments=None,
    bin_centers=None,
):
    """Convert vertex-wise data to spatially-binned parcels using geodesic zone bins.

    Each parcel is divided into n_bins contiguous zones ordered by geodesic distance
    from a seed region. See create_geodesic_bins for the full algorithm.

    Args:
        data (np.ndarray): Shape (n_verts,). Vertex-wise data values.
        atlas (np.ndarray): Shape (n_verts,). Atlas parcel indices.
        labels (array-like): Parcel indices to process.
        distances (np.ndarray): Shape (n_verts,). Per-vertex geodesic distances from
            the seed region (concatenate two compute_geodesic_distance outputs).
        n_bins (int): Bins per parcel. Default 5. Ignored when n_nodes_per_bin is set.
        n_nodes_per_bin (int or None): If set, n_bins is computed per parcel as
            max(1, n_valid_vertices // n_nodes_per_bin). Default None.
        label_groups (dict or None): Optional group_name -> list[int] for cross-parcel
            pooling. See create_geodesic_bins for details. Default None.
        target_density (str): fsaverage density. Default '10k'.
        surface (str): Surface geometry. Default 'pial'.
        mask (np.ndarray or None): Binary vertex mask (1=valid). None = all included.
        coverage_threshold (float): Min fraction of parcel vertices that must be
            unmasked for the parcel to appear in output. Default 0.5.

    Returns:
        pd.DataFrame: One row per (parcel/group, bin) pair. Columns:
            label       int/str  Parcel index (int) or group name (str)
            bin         int      Bin index (0 = closest to seed, N-1 = farthest)
            bin_label   str      'geodesic_1' through 'geodesic_N' (1-indexed)
            bin_center  float    Mean geodesic distance (mm) from seed for this bin
            value       float    Mean data value of unmasked vertices in this bin
            coverage    float    Fraction of parcel vertices that are unmasked
            n_voxels    int      Number of unmasked vertices contributing to this bin
    """
    if atlas.ndim > 1:
        atlas = atlas.reshape(-1)

    unique_labels = np.unique(labels)
    if bin_assignments is None or bin_centers is None:
        bin_assignments, bin_centers = create_geodesic_bins(
            atlas,
            unique_labels,
            distances,
            n_bins=n_bins,
            n_nodes_per_bin=n_nodes_per_bin,
            label_groups=label_groups,
            target_density=target_density,
            surface=surface,
        )

    rows = []
    for key, (region_idx, bins) in bin_assignments.items():
        # Region-level coverage gate — same logic as data_to_parcel
        coverage = (
            float(np.sum(mask[region_idx]) / len(region_idx))
            if mask is not None
            else 1.0
        )
        if coverage < coverage_threshold:
            continue

        centers = bin_centers[key]
        k_bins = len(centers)

        for b in range(k_bins):
            # Gather vertices in this bin; bin == -1 (medial wall) never matches b >= 0
            bin_verts = region_idx[bins == b]
            if len(bin_verts) == 0:
                continue
            if mask is not None:
                bin_verts = bin_verts[mask[bin_verts].astype(bool)]
            if len(bin_verts) == 0:
                continue

            rows.append(
                {
                    "label": key,
                    "bin": b,
                    "bin_label": f"geodesic_{b + 1}",  # 1-indexed for readability
                    "bin_center": float(centers[b]),
                    "value": float(np.nanmean(data[bin_verts])),
                    "coverage": coverage,
                    "n_voxels": len(bin_verts),  # unmasked vertices in this bin
                }
            )

    return pd.DataFrame(rows)


def combine_atlases(
    atlas_list,
    atlas_names=None,
    atlas_labels=None,
    overlap_threshold=0.5,
    atlas_priority=None,
):
    """Combine multiple atlases into a single atlas, handling overlaps based on priority.

    In overlapping areas, the atlas with higher priority takes precedence. Non-overlapping
    parts of regions are preserved even if they overlap with higher priority regions elsewhere.

    Args:
        atlas_list (list): List of numpy arrays, each representing an atlas
        atlas_names (list, optional): List of names for each atlas. If None, uses 'atlas_0', 'atlas_1', etc.
        atlas_labels (list, optional): List of label DataFrames for each atlas. Each DataFrame should have
            'Parcel Index' and 'Aggregate Label' columns. If None, only numeric indices will be used.
        overlap_threshold (float, optional): Threshold for considering regions as overlapping. Default is 0.5.
        atlas_priority (list, optional): List of atlas names in order of priority. Earlier atlases take precedence
            over later ones in overlapping regions. If None, no priority is applied.

    Returns:
        tuple: (combined_atlas, parcel_info)
            - combined_atlas: numpy array where each region gets a unique label
            - parcel_info: pandas.DataFrame with columns:
                - Parcel Index: unique label in combined atlas
                - Area Name: region name
                - Aggregate Label: atlas name
                - Overlapping Regions: list of overlapping region names
    """
    # Input validation
    if atlas_names is None:
        atlas_names = [f"atlas_{i}" for i in range(len(atlas_list))]

    if len(atlas_list) != len(atlas_names):
        raise ValueError("Number of atlases must match number of atlas names")

    if atlas_labels is not None and len(atlas_list) != len(atlas_labels):
        raise ValueError("Number of atlases must match number of label DataFrames")

    # Set up priority mapping
    if atlas_priority is not None:
        missing_atlases = set(atlas_priority) - set(atlas_names)
        if missing_atlases:
            raise ValueError(
                f"Priority list contains unknown atlases: {missing_atlases}"
            )
        priority_map = {name: idx for idx, name in enumerate(atlas_priority)}
    else:
        priority_map = {name: idx for idx, name in enumerate(atlas_names)}

    # Find all regions and their overlaps
    regions, overlaps = _find_overlapping_regions(
        atlas_list, atlas_names, atlas_labels, overlap_threshold
    )

    # Create combined atlas
    combined_atlas = np.zeros_like(atlas_list[0])
    parcel_info = []
    next_label = 1

    # Track which voxels have been assigned
    assigned_voxels = np.zeros_like(combined_atlas, dtype=bool)

    # Process regions in priority order
    for region_label, (atlas_name, label) in sorted(
        regions.items(), key=lambda x: priority_map.get(x[1][0], float("inf"))
    ):
        # Get region mask
        atlas_idx = atlas_names.index(atlas_name)
        region_mask = atlas_list[atlas_idx] == label

        # Only assign label to voxels that haven't been assigned yet
        unassigned_mask = ~assigned_voxels & region_mask
        if np.any(unassigned_mask):
            combined_atlas[unassigned_mask] = next_label

            # Add to parcel info
            parcel_info.append(
                {
                    "Parcel Index": next_label,
                    "Area Name": region_label,
                    "Aggregate Label": atlas_name,
                    "Overlapping Regions": (
                        ", ".join(overlaps[region_label])
                        if overlaps[region_label]
                        else "None"
                    ),
                }
            )

            # Mark these voxels as assigned
            assigned_voxels[unassigned_mask] = True

            next_label += 1

    return combined_atlas, pd.DataFrame(parcel_info)


def get_atlas_difference_regions(atlas_list, atlas_names=None, atlas_labels=None):
    """Get a dictionary of regions unique to each atlas.

    Args:
        atlas_list (list): List of numpy arrays, each representing an atlas
        atlas_names (list, optional): List of names for each atlas. If None, uses 'atlas_0', 'atlas_1', etc.
        atlas_labels (list, optional): List of label DataFrames for each atlas. Each DataFrame should have
            'Parcel Index' and 'Aggregate Label' columns. If None, only numeric indices will be used.

    Returns:
        tuple: (unique_regions, parcel_info)
            - unique_regions: dict mapping atlas names to lists of their unique region labels
            - parcel_info: pandas.DataFrame with parcel information
    """
    combined_atlas, parcel_info = combine_atlases(atlas_list, atlas_names, atlas_labels)

    # Create dictionary of unique regions per atlas
    unique_regions = {name: [] for name in atlas_names}

    # For each atlas
    for atlas_idx, (atlas, atlas_name) in enumerate(zip(atlas_list, atlas_names)):
        # Get unique labels in this atlas
        unique_labels = np.unique(atlas)
        unique_labels = unique_labels[unique_labels != 0]  # Exclude background

        # For each unique label in this atlas
        for label in unique_labels:
            # Create mask for this region
            region_mask = atlas == label

            # Get overlapping regions in combined atlas
            overlapping_regions = combined_atlas[region_mask]
            overlapping_labels = np.unique(
                overlapping_regions[overlapping_regions != 0]
            )

            # If this region is labeled with this atlas's number in the combined atlas
            if len(overlapping_labels) == 1 and overlapping_labels[0] == atlas_idx + 1:
                unique_regions[atlas_name].append(int(label))

    return unique_regions, parcel_info
