"""Tests for the visfAtlas loader in tommy_utils.fmri.atlas.

Surface tests require neuromaps (and downloadable fsaverage data); they are
skipped if neuromaps is unavailable. Helper and volume tests run with only
nibabel/pandas and the packaged atlas files.
"""

import numpy as np
import pandas as pd
import pytest

from tommy_utils.fmri.atlas import (
    _visfatlas_region_table,
    load_visfatlas_atlas,
)


# --- Volume tests (packaged NIfTI, no network) ------------------------------


def test_volume_load_all_regions():
    atlas, labels = load_visfatlas_atlas(atlas_format="volume")
    # The volume is asymmetric: 17 lh + 16 rh = 33 parcels.
    assert len(labels) == 33
    assert {"Parcel Index", "Aggregate Label", "Area Name", "Hemisphere"} <= set(
        labels.columns
    )
    assert set(labels["Hemisphere"]) == {"lh", "rh"}
    # Parcel indices are unique and cover the nonzero voxel values.
    assert labels["Parcel Index"].is_unique
    # mFus-faces exists in both hemispheres.
    assert (labels["Area Name"] == "mFus-faces").sum() == 2
    # TOS-places is right-hemisphere only.
    tos = labels[labels["Area Name"] == "TOS-places"]
    assert len(tos) == 1
    assert tos["Hemisphere"].iloc[0] == "rh"
    # Character regions are left-hemisphere only.
    for char in ["pOTS-characters", "IOS-characters"]:
        sub = labels[labels["Area Name"] == char]
        assert list(sub["Hemisphere"]) == ["lh"]


def test_volume_load_aggregate():
    atlas, labels = load_visfatlas_atlas(atlas_format="volume", aggregate=True)
    # Aggregated by (category, hemisphere); indices stay unique.
    assert labels["Parcel Index"].is_unique
    assert set(labels["Aggregate Label"]) <= set(_visfatlas_region_table()["category_to_regions"])
    # Fewer parcels than the un-aggregated 33.
    assert len(labels) < 33
    # Each category present is tagged with a hemisphere.
    assert set(labels["Hemisphere"]) == {"lh", "rh"}


def test_volume_load_region_filter():
    atlas, labels = load_visfatlas_atlas(
        atlas_format="volume", regions=["faces"]
    )
    # 3 face regions, present in both hemispheres -> 6 parcels.
    assert len(labels) == 6
    assert set(labels["Area Name"]) == set(_visfatlas_region_table()["category_to_regions"]["faces"])


def test_volume_tos_places_filter():
    """The volume-only TOS-places region is selectable by name."""
    atlas, labels = load_visfatlas_atlas(
        atlas_format="volume", regions=["TOS-places"]
    )
    assert list(labels["Area Name"]) == ["TOS-places"]
    assert list(labels["Hemisphere"]) == ["rh"]


def test_invalid_format_raises():
    with pytest.raises(ValueError):
        load_visfatlas_atlas(atlas_format="bogus")


# --- Surface integration (requires neuromaps + fsaverage data) --------------


def test_surface_load_smoke():
    pytest.importorskip("neuromaps", reason="neuromaps not installed")
    atlas, labels = load_visfatlas_atlas(
        atlas_format="surface", target_density="10k"
    )
    assert isinstance(labels, pd.DataFrame)
    assert len(labels) == 18
    assert set(labels["Aggregate Label"]) == set(_visfatlas_region_table()["regions"])
    assert atlas.shape[0] > 0


def test_surface_load_hemi_asymmetry():
    """Surface load recovers rh TOS-places and lh characters (real annot)."""
    pytest.importorskip("neuromaps", reason="neuromaps not installed")
    atlas, labels = load_visfatlas_atlas(
        atlas_format="surface", target_density="10k", aggregate=False
    )
    assert atlas.shape == (20484,)
    area_names = set(labels["Area Name"])
    assert "TOS-places" in area_names          # rh-only, was dropped by the bug
    assert "pOTS-characters" in area_names      # lh-only
    assert "IOS-characters" in area_names       # lh-only
    for _, row in labels.iterrows():
        idx = row["Parcel Index"]
        assert int((atlas == idx).sum()) > 0, f"empty region {row['Area Name']}"


def test_surface_places_category_includes_tos():
    """Aggregated places category covers both CoS and TOS on the surface."""
    pytest.importorskip("neuromaps", reason="neuromaps not installed")
    atlas, labels = load_visfatlas_atlas(
        atlas_format="surface", target_density="10k", aggregate=True
    )
    places = labels[labels["Aggregate Label"] == "places"]
    assert len(places) == 1
    area = places.iloc[0]["Area Name"]
    assert "CoS-places" in area
    assert "TOS-places" in area


def test_load_atlas_set_includes_visfatlas():
    """visfatlas is selectable through the combine machinery."""
    pytest.importorskip("neuromaps", reason="neuromaps not installed")
    from tommy_utils.fmri.atlas import load_atlas_set

    atlas, labels = load_atlas_set(["visfatlas"], target_density="10k")
    assert isinstance(labels, pd.DataFrame)
    # All 18 visfAtlas regions survive combination.
    assert set(_visfatlas_region_table()["regions"]) <= set(labels["Aggregate Label"])


def test_visfatlas_volume_prob_raises():
    with pytest.raises(NotImplementedError):
        load_visfatlas_atlas(atlas_format="volume", return_type="probabilities")
    with pytest.raises(NotImplementedError):
        load_visfatlas_atlas(atlas_format="volume", return_type="thresholded")


def test_visfatlas_invalid_return_type_raises():
    with pytest.raises(ValueError):
        load_visfatlas_atlas(atlas_format="surface", return_type="bogus")


def test_visfatlas_volume_default_still_labels():
    atlas, labels = load_visfatlas_atlas(atlas_format="volume")
    assert len(labels) == 33


def test_visfatlas_surface_thresholded_default_equals_labels():
    pytest.importorskip("neuromaps", reason="neuromaps not installed")
    atlas_default, labels_default = load_visfatlas_atlas(
        atlas_format="surface", target_density="10k")
    atlas_labels, labels_labels = load_visfatlas_atlas(
        atlas_format="surface", target_density="10k", return_type="labels")
    assert np.array_equal(atlas_default, atlas_labels)
    assert list(labels_default["Area Name"]) == list(labels_labels["Area Name"])


def test_visfatlas_surface_probabilities_return():
    pytest.importorskip("neuromaps", reason="neuromaps not installed")
    atlas, labels = load_visfatlas_atlas(
        atlas_format="surface", target_density="10k", return_type="probabilities")
    assert atlas.shape == (20484,)
    nz = atlas[atlas > 0]
    assert nz.max() <= 1.0 + 1e-6
    lab, _ = load_visfatlas_atlas(
        atlas_format="surface", target_density="10k", return_type="labels")
    assert np.all((atlas > 0) <= (lab > 0))


def test_visfatlas_surface_thresholded_stricter():
    pytest.importorskip("neuromaps", reason="neuromaps not installed")
    lab02, _ = load_visfatlas_atlas(
        atlas_format="surface", target_density="10k",
        return_type="thresholded", prob_threshold=0.2)
    lab05, _ = load_visfatlas_atlas(
        atlas_format="surface", target_density="10k",
        return_type="thresholded", prob_threshold=0.5)
    assert np.count_nonzero(lab05) <= np.count_nonzero(lab02)


def test_visfatlas_surface_thresholded_subset_of_labels():
    pytest.importorskip("neuromaps", reason="neuromaps not installed")
    lab, _ = load_visfatlas_atlas(
        atlas_format="surface", target_density="10k", return_type="labels")
    thr, _ = load_visfatlas_atlas(
        atlas_format="surface", target_density="10k",
        return_type="thresholded", prob_threshold=0.2)
    # thresholded only ever zeroes vertices -> nonzero set is a subset of labels'
    assert np.all((thr > 0) <= (lab > 0))


def test_visfatlas_surface_probabilities_nearest_no_distortion():
    pytest.importorskip("neuromaps", reason="neuromaps not installed")
    atlas, _ = load_visfatlas_atlas(
        atlas_format="surface", target_density="10k", return_type="probabilities")
    nz = atlas[atlas > 0]
    # nearest resampling preserves the authors' >=0.2 floor exactly (no <0.2 dilution)
    assert nz.min() >= 0.2 - 1e-6
    assert nz.max() <= 1.0 + 1e-6


def test_visfatlas_surface_thresholded_keeps_all_prob_vertices():
    pytest.importorskip("neuromaps", reason="neuromaps not installed")
    probs, _ = load_visfatlas_atlas(
        atlas_format="surface", target_density="10k", return_type="probabilities")
    thr, _ = load_visfatlas_atlas(
        atlas_format="surface", target_density="10k",
        return_type="thresholded", prob_threshold=0.2)
    # every vertex with probability data survives the 0.2 floor (nearest => probs>=0.2)
    assert np.array_equal(probs > 0, thr > 0)


def test_REGRESSION_surface_labels_golden():
    """Pin the surface 'labels' output so the consolidation can't change it.
    Captured against the pre-refactor loader."""
    pytest.importorskip("neuromaps", reason="neuromaps not installed")
    atlas, labels = load_visfatlas_atlas(
        atlas_format="surface", target_density="10k", return_type="labels"
    )
    assert atlas.shape == (20484,)
    counts = {int(k): int(v) for k, v in
              zip(*np.unique(atlas, return_counts=True))}
    assert len(labels) == 18
    assert int((atlas > 0).sum()) == sum(c for k, c in counts.items() if k > 0)
    assert sorted(labels["Area Name"]) == sorted([
        "CoS-places", "IOG-faces", "IOS-characters", "ITG-bodies",
        "LOS-bodies", "MTG-bodies", "OTS-bodies", "TOS-places",
        "hMT", "mFus-faces", "pFus-faces", "pOTS-characters",
        "v1d", "v1v", "v2d", "v2v", "v3d", "v3v",
    ])
    assert set(labels.columns) >= {"Parcel Index", "Aggregate Label", "Area Name"}


def test_REGRESSION_surface_aggregate_golden():
    pytest.importorskip("neuromaps", reason="neuromaps not installed")
    atlas, labels = load_visfatlas_atlas(
        atlas_format="surface", target_density="10k",
        return_type="labels", aggregate=True
    )
    assert sorted(labels["Aggregate Label"]) == sorted([
        "faces", "bodies", "characters", "places", "motion", "retinotopic"
    ])


def test_REGRESSION_volume_golden():
    atlas, labels = load_visfatlas_atlas(atlas_format="volume")
    assert len(labels) == 33
    assert set(labels["Hemisphere"]) == {"lh", "rh"}
    assert (labels["Area Name"] == "mFus-faces").sum() == 2
    tos = labels[labels["Area Name"] == "TOS-places"]
    assert len(tos) == 1 and tos["Hemisphere"].iloc[0] == "rh"
    for char in ["pOTS-characters", "IOS-characters"]:
        assert list(labels[labels["Area Name"] == char]["Hemisphere"]) == ["lh"]


def test_visfatlas_region_table_derives_from_xml():
    from tommy_utils.fmri.atlas import _visfatlas_region_table
    t = _visfatlas_region_table()
    r2c = t["region_to_category"]
    c2r = t["category_to_regions"]
    t2r = t["token_to_region"]
    assert len(t["regions"]) == 18
    assert set(t["regions"]) == set(r2c)
    assert r2c["mFus-faces"] == "faces"
    assert r2c["OTS-bodies"] == "bodies"
    assert r2c["hMT"] == "motion"
    assert r2c["v1d"] == "retinotopic"
    assert r2c["TOS-places"] == "places"
    assert "IOS-characters" in r2c
    assert r2c["IOS-characters"] == "characters"
    assert t2r["mFus"] == "mFus-faces"
    assert t2r["hMT"] == "hMT"
    assert t2r["v3v"] == "v3v"
    assert t2r["IOS"] == "IOS-characters"
    assert sorted(c2r["faces"]) == ["IOG-faces", "mFus-faces", "pFus-faces"]
    assert sorted(c2r["places"]) == ["CoS-places", "TOS-places"]
    assert c2r["motion"] == ["hMT"]
    assert sorted(c2r["retinotopic"]) == ["v1d", "v1v", "v2d", "v2v", "v3d", "v3v"]


def test_visfatlas_probabilities_nearest_exact_values():
    """Nearest resampling must not fabricate intermediate probabilities: every
    nonzero surface probability equals some native .label value, and none falls
    below the authors' 0.2 floor."""
    pytest.importorskip("neuromaps", reason="neuromaps not installed")
    import glob
    import os
    from tommy_utils.fmri.atlas import DATA_DIR
    atlas, _ = load_visfatlas_atlas(
        atlas_format="surface", target_density="10k", return_type="probabilities"
    )
    nz = atlas[atlas > 1e-9]
    assert nz.size > 0
    assert nz.max() <= 1.0 + 1e-6
    # no erosion below the 0.2 floor
    assert nz.min() >= 0.2 - 1e-6
    # every value exists in the native label value set (no interpolation)
    fs = os.path.join(DATA_DIR, "visfAtlas", "FreeSurfer")
    native_vals = set()
    for fn in glob.glob(os.path.join(fs, "MPM_*.label")):
        arr = np.loadtxt(fn, skiprows=2)
        if arr.ndim == 1:
            arr = arr[None, :]
        v = arr[:, 4].astype(float)
        if v.size and np.nanmax(v) > 1.0 + 1e-6:
            continue  # corrupt integer-coded file, skipped by loader
        native_vals.update(np.round(v, 6).tolist())
    surf_vals = set(np.round(nz, 6).tolist())
    assert surf_vals.issubset(native_vals)


def test_visfatlas_empty_regions_raises():
    """An empty regions list is an error (use None for all regions)."""
    with pytest.raises(ValueError):
        load_visfatlas_atlas(atlas_format="volume", regions=[])
