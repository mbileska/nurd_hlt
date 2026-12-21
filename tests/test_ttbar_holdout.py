import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from scripts import evaluate_ttbar_holdout as evaluation, run_split_inputs as split
from scripts.index_outputs import make_index
from scripts.prepare_ttbar_holdout import ROLES, aligned_weights, disjoint_ids, prepare
from utils.hlt_data import MANIFEST_FORMAT, load_hlt_sample

ROOT = Path(__file__).resolve().parents[1]


def production_fixture(root):
    rng = np.random.default_rng(173)
    root.mkdir()
    (root / "FULL_VALIDATION_PASSED").touch()
    for j, split in enumerate(("train", "test")):
        (root / split).mkdir()
        cats = np.repeat([0, 6, 9, 12, 15, 18, 21, 27, 31], 90)
        lab = np.repeat([1, 3, 3, 3, 0, 0, 0, 2, 2], 90)
        n = len(lab)
        ids = np.column_stack((lab, np.full(n, j), np.ones(n, int), np.arange(n)))
        pf = rng.random((n, 6, 7), dtype=np.float32)
        pf[..., 6] = 211
        pf[..., 5] = 1
        obj = rng.random((n, 23, 4), dtype=np.float32) * 30
        arrays = {"pf": pf, "obj": obj, "label": lab, "event_id": ids, "background_category": cats}
        for key, array in arrays.items():
            np.save(root / split / f"{key}.npy", array)
        (root / split / "sample.json").write_text(json.dumps({"format": MANIFEST_FORMAT, "arrays": {
            k: {"path": f"{k}.npy", "shape": list(v.shape), "dtype": str(v.dtype)} for k, v in arrays.items()}}))
        weights = rng.uniform(.9, 1.1, n) * np.where(lab == 2, .01, 1)
        np.savez(root / f"weight_{split}.npz", weights=weights, event_id=ids, weight_scope="all_events")
    return root


def test_train3m_views_are_disjoint_and_preserve_weights_and_rows(tmp_path):
    source = production_fixture(tmp_path / "converted_v1")
    dest = tmp_path / "inputs"
    result = prepare(source, dest)
    assert result["train_ttbar_rows_discarded"] == 180
    role_rows = []
    for role, split in zip(ROLES, ("train", "train", "test", "test")):
        sample = load_hlt_sample(dest / role / "sample.json")
        orig = load_hlt_sample(source / split / "sample.json")
        idx = np.load(dest / role / "rows.npy")
        weights, meta = aligned_weights(dest / role / "weights.npz", sample)
        expected, _ = aligned_weights(source / f"weight_{split}.npz", orig)
        assert meta["alignment_verified"]
        np.testing.assert_array_equal(weights, expected[idx])
        torch.testing.assert_close(sample["pf"], orig["pf"][idx])
        assert set(sample["label"].tolist()) == ({2} if role == "ttbar_signal" else {0, 1, 3})
        assert not list((dest / role).glob("pf*.npy"))
        role_rows.append(sample["event_id"].numpy())
    disjoint_ids(*role_rows)
    with pytest.raises(ValueError, match="unique composite"):
        disjoint_ids(role_rows[0], role_rows[0])
    with pytest.raises(FileExistsError):
        prepare(source, dest)
    np.save(dest / ROLES[0] / "rows.npy", np.array([0, 0]))
    with pytest.raises(ValueError, match="sorted, unique"):
        load_hlt_sample(dest / ROLES[0] / "sample.json")


def test_injection_includes_control_region_contamination():
    to_stats = lambda yields: {r: {"yield": y} for r, y in zip("ABCD", yields)}
    rows = evaluation.injection_table(to_stats([10, 20, 20, 40]), to_stats([2, 1, 0, 0]), [0, 1, 10], 1.)
    assert rows[1]["true_signal_A"] == 2
    assert rows[1]["raw_ABCD_predicted_A"] == pytest.approx(10.5)
    assert rows[1]["net_recovered_signal_fraction"] == pytest.approx(.75)
    assert rows[2]["S_over_B_B"] == .5


def test_mixture_calibration_uses_full_population_denominator():
    rng = np.random.default_rng(381)
    data = {"ae": rng.random(7000), "md": rng.random(7000), "weight": rng.uniform(.9, 1.1, 7000)}
    full = data["weight"].sum()
    cut = evaluation.choose_cuts(data, full, .01, (20, 20, 20, 20))["candidate"]
    assert cut is not None
    assert cut["A_efficiency_original_full_background"] == pytest.approx(.01, rel=.05)
    tail = evaluation.select(data, .99)
    assert evaluation.choose_cuts(tail, full, .01, (20, 20, 20, 20))["candidate"] is None


def test_fresh_training_score_and_report_smoke(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = production_fixture(tmp_path / "converted_v1")
    inputs = tmp_path / "inputs"
    prepare(source, inputs, calibration_fraction=.28)
    train = inputs / "background_train"
    common = ["--data", str(train / "sample.json"), "--gen_weight_path", str(train / "weights.npz"),
              "--local_testing", "1", "--epochs", "1", "--batch_size", "64"]
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    ae_out = tmp_path / "checkpoints/ae"
    ae = ae_out / "checkpoint_ae.pth"
    model = tmp_path / "checkpoints/hlt/hlt/nurd/checkpoint_main.pth.tar"
    for module, cmd in (("train_ae.py", ["--output_dir", str(ae_out), "--enc_nodes", "12", "--dec_nodes", "12"]),
                        ("train_hlt.py", ["--ae_ckpt", str(ae), "--exp_name", "nurd", "--target_scheme", "decay8",
                                           "--balance_strata", "1", "--nurd_enabled", "1", "--critic_shuffle_mode",
                                           "weighted_within_class", "--contrast_weight", ".3", "--embed_size", "8",
                                           "--num_layers", "1", "--num_heads", "2", "--dim_ff", "16", "--linear_dim", "3"])):
        process = subprocess.run([sys.executable, str(ROOT / module), *common, *cmd], cwd=tmp_path,
                                 capture_output=True, text=True, timeout=90)
        assert process.returncode == 0, process.stdout + process.stderr
    scores = tmp_path / "scores"
    args = argparse.Namespace(inputs=inputs, ae=ae, model=model, output=scores, device="cpu", batch_size=64,
                              acceptance=.19, minimums=(1, 1, 1, 1), code_commit="test")
    real = evaluation.read_role
    def audited_read(inputs, preparation, role):
        if role in ("background_check", "ttbar_signal"):
            assert (scores / "frozen_plan.json").is_file()
        return real(inputs, preparation, role)
    monkeypatch.setattr(evaluation, "read_role", audited_read)
    torch.set_num_threads(1)
    evaluation.score(args)
    assert set(evaluation.load_npz(scores / "ttbar_signal.npz")["parent"]) == {2}
    assert len(json.loads((scores / "frozen_plan.json").read_text())["class_names"]) == 7
    report = tmp_path / "evaluation"
    a = argparse.Namespace(scores=scores, output=report, injections=(0, 1, 1000), kde_grid=10)
    evaluation.report(a)
    d = json.loads((report / "ttbar_holdout_summary.json").read_text())
    assert set(d["results"]) == {"full", "ae_top10"}
    assert not d["signal_and_checking_used_for_cut_selection"]
    assert d["results"]["full"]["status"] == "fixed_cuts_checked"
    assert d["results"]["ae_top10"]["status"] == "no_valid_calibration_point"
    assert sum(x["raw_count"] for x in d["results"]["full"]["ttbar_regions"].values()) == 180
    assert (report / "injections.csv").is_file()
    assert (report / "injection_recovery.png").is_file()
    assert (report / "full/plots/hist2d_ttbar.png").is_file()

    run = tmp_path / "split_inputs"
    run.mkdir()
    split.prepare(run, tmp_path)
    for arm in split.ARMS:
        split.train(run, arm, "split-test")
        new = torch.load(split.model_path(run, arm), map_location="cpu", weights_only=False)
        assert new["config"]["pf_input_mode"] == split.ARMS[arm][0]
        if arm == "topology_double":
            assert new["tail_training"]["events"] > 1
            assert new["train_metrics"]["effective_tail_lambda_info"] == pytest.approx(1.)
            assert new["train_metrics"]["tail_critic_loss"] > 0
            assert "state_dict_tail_critic" in new
        split.score(run, arm, argparse.Namespace(device="cpu", batch_size=64, commit="split-test"))
        arm_report = argparse.Namespace(scores=run / "scores" / arm, output=run / "evaluation" / arm,
                                        injections=(0, 1, 1000), kde_grid=10)
        evaluation.report(arm_report)
        old_scores = evaluation.load_npz(scores / "background_check.npz")
        new_scores = evaluation.load_npz(arm_report.scores / "background_check.npz")
        np.testing.assert_array_equal(old_scores["ae"], new_scores["ae"])
    split.compare(run, tuple(split.ARMS), run / "comparison")
    result = json.loads((run / "comparison/comparison.json").read_text())
    assert set(result["probes_and_classification"]) == set(split.ARMS)
    assert result["frozen_AE_threshold"] == d["AE_thresholds"]["ae_top10"]
    assert any(point["method"] == "ae_only" for point in result["rows"])
    assert (run / "comparison/matched_acceptance_comparison.png").is_file()


def test_output_index_preserves_existing_paths_and_is_repeatable(tmp_path):
    old = tmp_path / "abcd_existing"
    new = tmp_path / "ttbar-test" / "test_run"
    old.mkdir()
    new.mkdir(parents=True)
    (old / "result.txt").write_text("keep me")
    for _ in range(2):
        make_index(tmp_path)
    browser = tmp_path / "_browse"
    assert (browser / "06-legacy-and-baselines/abcd_existing/result.txt").read_text() == "keep me"
    assert (browser / "01-ttbar-rediscovery/ttbar-test--test_run").resolve() == new
    assert (old / "result.txt").is_file()
