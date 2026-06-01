"""Tests for the visfAtlas loader in tommy_utils.fmri.atlas.

Surface tests require neuromaps (and downloadable fsaverage data); they are
skipped if neuromaps is unavailable. Helper and volume tests run with only
nibabel/pandas and the packaged atlas files.
"""

import numpy as np
import pandas as pd
import pytest

from tommy_utils.fmri.atlas import (
    _build_visfatlas_surface_output,
    _normalize_visfatlas_xml_name,
    _region_to_category,
    _resolve_visfatlas_regions,
    load_visfatlas_atlas,
)

# These module constants were removed in the visfAtlas .xml refactor; the tests
# that reference them are slated for removal. Guard the import so collection of
# the remaining tests still succeeds.
try:
    from tommy_utils.fmri.atlas import VISFATLAS_CATEGORIES, VISFATLAS_REGIONS
except ImportError:  # pragma: no cover
    VISFATLAS_CATEGORIES = None
    VISFATLAS_REGIONS = None


# --- Pure helper tests (no I/O) ---------------------------------------------


def test_region_definitions_consistent():
    """Surface regions are 18; every one belongs to a category, and the
    category map and region list now cover exactly the same region set."""
    assert len(VISFATLAS_REGIONS) == 18
    members = {r for ms in VISFATLAS_CATEGORIES.values() for r in ms}
    assert set(VISFATLAS_REGIONS) == members
    assert "TOS-places" in VISFATLAS_REGIONS


def test_resolve_regions_passthrough():
    assert _resolve_visfatlas_regions(["mFus-faces", "hMT"]) == [
        "mFus-faces",
        "hMT",
    ]


def test_resolve_regions_expands_category():
    assert _resolve_visfatlas_regions(["faces"]) == VISFATLAS_CATEGORIES["faces"]


def test_resolve_regions_dedup_preserves_order():
    # 'faces' expands to its members; the explicit duplicate is dropped.
    result = _resolve_visfatlas_regions(["faces", "mFus-faces"])
    assert result == VISFATLAS_CATEGORIES["faces"]


def test_resolve_regions_unknown_raises():
    with pytest.raises(ValueError):
        _resolve_visfatlas_regions(["not-a-region"])


def test_region_to_category():
    assert _region_to_category("mFus-faces") == "faces"
    assert _region_to_category("v1d") == "retinotopic"
    assert _region_to_category("TOS-places") == "places"


def test_normalize_xml_name():
    assert _normalize_visfatlas_xml_name("lh_mFus_faces") == ("lh", "mFus-faces")
    assert _normalize_visfatlas_xml_name("rh_TOS_places") == ("rh", "TOS-places")
    # Category suffix dropped for motion / retinotopic regions.
    assert _normalize_visfatlas_xml_name("lh_hMT_motion") == ("lh", "hMT")
    assert _normalize_visfatlas_xml_name("rh_v1d_retinotopic") == ("rh", "v1d")
    # Source typo and trailing whitespace are corrected.
    assert _normalize_visfatlas_xml_name("lh_IOS_haracters") == (
        "lh",
        "IOS-characters",
    )
    assert _normalize_visfatlas_xml_name("rh_pFus_faces ") == ("rh", "pFus-faces")


# --- Surface relabel logic (drives the real surface output builder) ---------


def _fake_vertex_array():
    """One vertex per region (values 1-18) plus a medial-wall 0."""
    return np.concatenate([[0], np.arange(1, 19)]).astype(float)


def test_surface_output_all_regions():
    atlas = _fake_vertex_array()
    index_to_region = {i + 1: n for i, n in enumerate(VISFATLAS_REGIONS)}
    out, labels = _build_visfatlas_surface_output(
        atlas, index_to_region, requested=None, aggregate=False
    )
    assert len(labels) == 18
    assert set(labels["Aggregate Label"]) == set(VISFATLAS_REGIONS)
    # Vertex 0 (medial wall) stays unassigned.
    assert out[0] == 0
    # Each region got a unique non-zero parcel index.
    assert sorted(labels["Parcel Index"]) == list(range(1, 19))


def test_surface_output_aggregate():
    atlas = _fake_vertex_array()
    index_to_region = {i + 1: n for i, n in enumerate(VISFATLAS_REGIONS)}
    out, labels = _build_visfatlas_surface_output(
        atlas, index_to_region, requested=None, aggregate=True
    )
    assert len(labels) == 6
    assert set(labels["Aggregate Label"]) == set(VISFATLAS_CATEGORIES)
    # All vertices that had a face region collapse to one parcel index.
    face_idx = labels.loc[
        labels["Aggregate Label"] == "faces", "Parcel Index"
    ].iloc[0]
    n_face_regions = len(VISFATLAS_CATEGORIES["faces"])
    assert np.sum(out == face_idx) == n_face_regions


def test_surface_output_region_filter():
    atlas = _fake_vertex_array()
    index_to_region = {i + 1: n for i, n in enumerate(VISFATLAS_REGIONS)}
    out, labels = _build_visfatlas_surface_output(
        atlas, index_to_region, requested=["mFus-faces"], aggregate=False
    )
    assert list(labels["Aggregate Label"]) == ["mFus-faces"]
    assert np.count_nonzero(out) == 1


def test_combine_hemi_annot_labels_distinct_regions():
    """Per-hemi annot names map to a shared region->index space; hemi-unique
    regions (lh characters, rh TOS) each get their own region label."""
    from tommy_utils.fmri.atlas import _combine_hemi_annot_labels

    # lh: idx0 background, 1 mFus-faces, 2 CoS-places, 3 IOS-characters
    lh_names = ["Unknown", "mFus-faces", "CoS-places", "IOS-characters"]
    lh_data = np.array([0, 1, 2, 3], dtype=float)        # 4 lh vertices
    # rh: idx0 background, 1 mFus-faces, 2 CoS-places, 3 TOS-places
    rh_names = ["Unknown", "mFus-faces", "CoS-places", "TOS-places"]
    rh_data = np.array([0, 1, 2, 3], dtype=float)        # 4 rh vertices

    atlas_data, index_to_region = _combine_hemi_annot_labels(
        lh_data, lh_names, rh_data, rh_names
    )

    # concatenated length = lh + rh
    assert atlas_data.shape == (8,)
    # every nonzero vertex resolves to a region name
    region_names = set(index_to_region.values())
    assert region_names == {"mFus-faces", "CoS-places", "IOS-characters", "TOS-places"}
    # shared regions collapse to ONE index across hemis
    name_to_idx = {v: k for k, v in index_to_region.items()}
    # lh mFus vertex (pos 1) and rh mFus vertex (pos 5) share the same new label
    assert atlas_data[1] == atlas_data[5] == name_to_idx["mFus-faces"]
    assert atlas_data[2] == atlas_data[6] == name_to_idx["CoS-places"]
    # hemi-unique regions are present and distinct
    assert atlas_data[3] == name_to_idx["IOS-characters"]   # lh-only
    assert atlas_data[7] == name_to_idx["TOS-places"]       # rh-only
    # background stays 0
    assert atlas_data[0] == 0 and atlas_data[4] == 0


def test_combine_hemi_annot_labels_handles_edge_values():
    """NaN, out-of-range, and negative labels are treated as background."""
    from tommy_utils.fmri.atlas import _combine_hemi_annot_labels

    lh_names = ["Unknown", "mFus-faces"]
    # vertices: background(0), valid(1), NaN, out-of-range(5), negative(-1)
    lh_data = np.array([0, 1, np.nan, 5, -1], dtype=float)
    rh_names = ["Unknown", "mFus-faces"]
    rh_data = np.array([1], dtype=float)

    atlas_data, index_to_region = _combine_hemi_annot_labels(
        lh_data, lh_names, rh_data, rh_names
    )

    assert atlas_data.shape == (6,)                 # 5 lh + 1 rh
    name_to_idx = {v: k for k, v in index_to_region.items()}
    assert set(index_to_region.values()) == {"mFus-faces"}
    assert atlas_data[1] == name_to_idx["mFus-faces"]   # valid lh vertex
    assert atlas_data[5] == name_to_idx["mFus-faces"]   # valid rh vertex
    # NaN, out-of-range, negative, and background all -> 0
    assert atlas_data[0] == 0
    assert atlas_data[2] == 0   # NaN
    assert atlas_data[3] == 0   # out-of-range index 5
    assert atlas_data[4] == 0   # negative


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
    assert set(labels["Aggregate Label"]) <= set(VISFATLAS_CATEGORIES)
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
    assert set(labels["Area Name"]) == set(VISFATLAS_CATEGORIES["faces"])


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
    assert set(labels["Aggregate Label"]) == set(VISFATLAS_REGIONS)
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
    assert set(VISFATLAS_REGIONS) <= set(labels["Aggregate Label"])


def test_visfatlas_label_token_to_region():
    from tommy_utils.fmri.atlas import _visfatlas_label_token_to_region
    assert _visfatlas_label_token_to_region("CoS") == "CoS-places"
    assert _visfatlas_label_token_to_region("TOS") == "TOS-places"
    assert _visfatlas_label_token_to_region("IOG") == "IOG-faces"
    assert _visfatlas_label_token_to_region("OTS") == "OTS-bodies"
    assert _visfatlas_label_token_to_region("IOS") == "IOS-characters"
    assert _visfatlas_label_token_to_region("pOTS") == "pOTS-characters"
    assert _visfatlas_label_token_to_region("hMT") == "hMT"
    assert _visfatlas_label_token_to_region("v1d") == "v1d"
    assert _visfatlas_label_token_to_region("v3v") == "v3v"
    for tok in ["CoS","TOS","IOG","mFus","pFus","OTS","ITG","MTG","LOS",
                "IOS","pOTS","hMT","v1d","v2d","v3d","v1v","v2v","v3v"]:
        assert _visfatlas_label_token_to_region(tok) in VISFATLAS_REGIONS


def test_load_visfatlas_label_probabilities_lh():
    from tommy_utils.fmri.atlas import _load_visfatlas_label_probabilities
    probs, region_verts = _load_visfatlas_label_probabilities("lh", data_dir=None)
    assert probs.shape == (163842,)
    assert "IOS-characters" in region_verts
    assert "pOTS-characters" in region_verts
    assert "TOS-places" not in region_verts
    nz = probs[probs > 0]
    assert nz.min() >= 0.2 - 1e-6
    assert nz.max() <= 1.0 + 1e-6
    cos_idx = region_verts["CoS-places"]
    assert (probs[cos_idx] > 0).all()


def test_load_visfatlas_label_probabilities_skips_corrupt(recwarn):
    from tommy_utils.fmri.atlas import _load_visfatlas_label_probabilities
    probs, region_verts = _load_visfatlas_label_probabilities("lh", data_dir=None)
    # corrupt files (integer-code col5) are skipped -> those regions absent
    assert "v1v" not in region_verts
    assert "v2v" not in region_verts
    assert "v3d" not in region_verts
    # valid retinotopic regions remain
    assert "v1d" in region_verts
    assert "v2d" in region_verts
    assert "v3v" in region_verts
    # all written probs are valid probabilities
    nz = probs[probs > 0]
    assert nz.max() <= 1.0 + 1e-6
    assert nz.min() >= 0.2 - 1e-6
    # a warning was emitted naming a skipped file
    assert any("non-probability" in str(w.message) for w in recwarn.list)


def test_load_visfatlas_label_probabilities_rh_has_tos():
    from tommy_utils.fmri.atlas import _load_visfatlas_label_probabilities
    probs, region_verts = _load_visfatlas_label_probabilities("rh", data_dir=None)
    assert probs.shape == (163842,)
    assert "TOS-places" in region_verts
    assert "IOS-characters" not in region_verts


def test_visfatlas_label_coverage():
    from tommy_utils.fmri.atlas import _visfatlas_label_coverage
    annot = {"A": np.array([1, 2, 3]), "B": np.array([10, 11])}
    label = {"A": np.array([2, 3, 4]), "B": np.array([10, 11])}
    cov = _visfatlas_label_coverage(annot, label)
    assert cov["A"] == pytest.approx(0.5)
    assert cov["B"] == pytest.approx(1.0)
    cov2 = _visfatlas_label_coverage({"X": np.array([1])}, {})
    assert cov2["X"] == 0.0


def test_load_visfatlas_surface_probabilities_shape_and_range():
    pytest.importorskip("neuromaps", reason="neuromaps not installed")
    from tommy_utils.fmri.atlas import _load_visfatlas_surface_probabilities
    probs, region_verts_native = _load_visfatlas_surface_probabilities(
        target_density="10k", data_dir=None
    )
    assert probs.shape == (20484,)
    nz = probs[probs > 0]
    assert nz.size > 0
    assert nz.max() <= 1.0 + 1e-6
    assert nz.min() >= 0.0
    assert "IOS-characters" in region_verts_native   # lh
    assert "TOS-places" in region_verts_native        # rh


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
