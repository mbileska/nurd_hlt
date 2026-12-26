import json

import numpy as np
import pytest
import torch

from scripts.convert_background_nanoaod import (charged_neutral_views, main as convert, calo_track_views,
                                               TRACK_FIELDS, TRACK_PT_LIMIT, DETECTOR_BRANCHES)
from scripts.run_charged_neutral import check_conversion, validate_training_views


def example(ak):
    return {f"ScoutingParticle_{k}": ak.Array(v) for k, v in {
        "pt": [[3000., 1500., 100., 5., 30., 1., 90.], [1., 12.], []],
        "eta": [[.1, .1, .1, -.5, .2, .3, 2.], [-.1, -.6], []],
        "phi": [[.1, .1, .1, -.5, .2, .3, 2.], [-.1, -.6], []],
        "dxy": [[0., 0., 7., 1., 6., 5., 1.], [0., 1.], []],
        "dxysig": [[0., 0., 7., 1., 6., 5., 1.], [0., 1.], []],
        "pdgId": [[22, 130, -211, -11, 211, 1, 0], [2, 11], []],
    }.items()}


def test_raw_views_are_disjoint_and_opposite_view_changes_do_not_displace_slots():
    ak = pytest.importorskip("awkward")
    raw = example(ak)
    baseline = charged_neutral_views(ak, raw, 2)
    assert baseline["neutral_count"].tolist() == [2, 0, 0]
    assert baseline["charged_count"].tolist() == [3, 1, 0]
    assert baseline["excluded_count"].tolist() == [2, 1, 0]
    np.testing.assert_array_equal(baseline["pf"][0, :, 0], [100., 30.])
    np.testing.assert_array_equal(baseline["neutral_pt_sum"], [4500., 0., 0.])
    pt, pid = raw["ScoutingParticle_pt"], abs(raw["ScoutingParticle_pdgId"])
    add_neutral = dict(raw, ScoutingParticle_pt=ak.where((pid == 22) | (pid == 130), 100 * pt, pt))
    add_charged = dict(raw, ScoutingParticle_pt=ak.where((pid == 211) | (pid == 11), 100 * pt, pt))
    np.testing.assert_array_equal(baseline["pf"], charged_neutral_views(ak, add_neutral, 2)["pf"])
    np.testing.assert_array_equal(baseline["obj"], charged_neutral_views(ak, add_charged, 2)["obj"])
    payload = {k: torch.from_numpy(v) for k, v in baseline.items()}
    payload["label"] = torch.ones(3)
    validate_training_views(payload, 2)
    payload["pf"][0, 0, 6] = 22
    with pytest.raises(ValueError, match="consistency"):
        validate_training_views(payload, 2)


def detector_example(ak):
    cells = np.tile(np.arange(251, -1, -1), (3, 1))
    raw = {"L1CICADAInput_et": ak.Array(cells), "L1CICADAInput_gctEta": ak.Array(cells // 18 + 4),
           "L1CICADAInput_gctPhi": ak.Array(cells % 18), "L1CICADAInput_present": ak.Array(np.ones_like(cells))}
    for k in TRACK_FIELDS:
        raw["ScoutingTrack_" + k] = ak.Array([[1., 2., 3., 4.], [], [1.]])
    return raw


def test_detector_independent_and_coordinate_order():
    ak = pytest.importorskip("awkward")
    raw = detector_example(ak)
    assert all(k.startswith(("L1CICADAInput_", "ScoutingTrack_")) for k in DETECTOR_BRANCHES[5:])
    baseline = calo_track_views(ak, raw, 3)
    np.testing.assert_allclose(baseline["obj"][0].ravel(), np.log1p(np.arange(252)), rtol=1e-6)
    np.testing.assert_array_equal(baseline["pf"][0, :, 0], [4, 3, 2])
    assert not baseline["pf"][1].any()
    from models.hlt_con import TrackPreProcessor
    encoded = TrackPreProcessor()(torch.from_numpy(baseline["pf"]))
    assert torch.isfinite(encoded).all() and not encoded[1].any()
    changed = dict(raw, ScoutingTrack_pt=raw["ScoutingTrack_pt"] * 1e8)
    track = calo_track_views(ak, changed, 3)
    np.testing.assert_array_equal(track["obj"], baseline["obj"])
    assert track["pf"].max() == TRACK_PT_LIMIT
    assert track["track_clipped"].tolist() == [4, 0, 1]
    changed = dict(raw, L1CICADAInput_et=raw["L1CICADAInput_et"] * 0)
    calo = calo_track_views(ak, changed, 3)
    np.testing.assert_array_equal(calo["pf"], baseline["pf"])
    assert not calo["obj"].any()
    with pytest.raises(ValueError, match="Duplicate"):
        calo_track_views(ak, dict(raw, L1CICADAInput_gctPhi=raw["L1CICADAInput_gctPhi"] * 0), 3)
    with pytest.raises(ValueError, match="Missing"):
        calo_track_views(ak, dict(raw, L1CICADAInput_present=raw["L1CICADAInput_present"] * 0), 3)


@pytest.mark.parametrize("detector", [False, True])
def test_raw_root_conversion_uses_only_view_branches_and_checks_weight_order(tmp_path, detector):
    ak = pytest.importorskip("awkward")
    uproot = pytest.importorskip("uproot")
    raw = dict(detector_example(ak) if detector else example(ak), event=np.arange(10, 13), run=np.full(3, 3), luminosityBlock=np.full(3, 2),
               Background_sample=np.zeros(3, dtype=int), Background_category=np.zeros(3, dtype=int))
    root = tmp_path / "fixture.root"
    with uproot.recreate(root) as file:
        file["Events"] = raw
    w = tmp_path / "weights.npz"
    ids = np.column_stack([raw[k] for k in ("Background_sample", "run", "luminosityBlock", "event")])
    values = dict(weight_scope="all_events", weights=np.array([1., 5., 2.]), event_id=ids,
                  background_sample=raw["Background_sample"], background_category=raw["Background_category"])
    np.savez(w, **values)
    destination = tmp_path / "out"
    args = [str(root), "--weights", str(w), "--charged-neutral", "--charged-cap", "2", "--expected-events", "3"]
    if detector:
        args = [str(root), "--weights", str(w), "--calo-track", "--track-cap", "3", "--expected-events", "3"]
    convert(args + ["--output-dir", str(destination)])
    assert check_conversion(destination)["track_cap" if detector else "charged_cap"] == (3 if detector else 2)
    event_to_weight = dict(zip(ids[:, -1], values["weights"]))
    for part in ("train", "test"):
        roles = json.loads((destination / part / "sample.json").read_text())
        assert roles["metadata"]["input_view"] == ("calo_track_v1" if detector else "charged_neutral_v1")
        with np.load(destination / f"weight_{part}.npz") as result:
            np.testing.assert_array_equal(np.load(destination / part / "event_id.npy"), result["event_id"])
            assert [event_to_weight[e] for e in result["event_id"][:, -1]] == result["weights"].tolist()
    np.savez(w, **(values | {"event_id": ids[::-1]}))
    with pytest.raises(ValueError, match="ROOT/weight event-ID mismatch"):
        convert(args + ["--output-dir", str(tmp_path / "wrong_order")])
