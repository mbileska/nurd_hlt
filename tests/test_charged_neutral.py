import json

import numpy as np
import pytest
import torch

from scripts.convert_background_nanoaod import charged_neutral_views, main as convert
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


def test_raw_root_conversion_uses_only_pf_branches_and_checks_weight_order(tmp_path):
    ak = pytest.importorskip("awkward")
    uproot = pytest.importorskip("uproot")
    raw = dict(example(ak), event=np.arange(10, 13), run=np.full(3, 3), luminosityBlock=np.full(3, 2),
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
    convert(args + ["--output-dir", str(destination)])
    assert check_conversion(destination)["charged_cap"] == 2
    event_to_weight = dict(zip(ids[:, -1], values["weights"]))
    for part in ("train", "test"):
        roles = json.loads((destination / part / "sample.json").read_text())
        assert roles["metadata"]["input_view"] == "charged_neutral_v1"
        with np.load(destination / f"weight_{part}.npz") as result:
            np.testing.assert_array_equal(np.load(destination / part / "event_id.npy"), result["event_id"])
            assert [event_to_weight[e] for e in result["event_id"][:, -1]] == result["weights"].tolist()
    np.savez(w, **(values | {"event_id": ids[::-1]}))
    with pytest.raises(ValueError, match="ROOT/weight event-ID mismatch"):
        convert(args + ["--output-dir", str(tmp_path / "wrong_order")])
