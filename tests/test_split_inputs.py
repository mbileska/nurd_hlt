import math
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

from models.hlt_con import HLTContrastiveModel, TopologyPFPreProcessor
from utils.hlt_split_diagnostics import fit_probe, probe_report


def test_della_calo_track_conversion_stops_after_audit(tmp_path):
    repo = tmp_path / "repo"
    (repo / "slurm").mkdir(parents=True)
    for name in ("launch_charged_neutral.sh", "submit_charged_neutral.sbatch"):
        shutil.copy(Path(__file__).resolve().parents[1] / "slurm" / name, repo / "slurm" / name)
    for args in (("init", "-q"), ("add", "slurm"), ("-c", "commit.gpgsign=false", "-c", "user.name=test",
                    "-c", "user.email=test@example.com", "commit", "-qm", "fixture")):
        subprocess.run(["git", *args], cwd=repo, check=True)
    for name in ("inputs/preparation.json", "scores/frozen_plan.json", "checkpoints/hlt/hlt/nurd/checkpoint_main.pth.tar"):
        path = tmp_path / "ref" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
    batch = tmp_path / "sbatch"
    batch.write_text("""#!/bin/bash
echo "$STAGE $VIEW_KIND $CN_CONVERTED $*" >> "$BASE/jobs"
wc -l < "$BASE/jobs"
""")
    batch.chmod(0o755)
    weights, roots = tmp_path / "weights.npz", tmp_path / "roots.txt"
    weights.write_text("fixture")
    roots.write_text("/della/first.root\n")
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", BASE=str(tmp_path),
               PHYSICS_WEIGHTS=str(weights), ROOT_LIST=str(roots))
    subprocess.run(["bash", "slurm/launch_charged_neutral.sh", "calo-convert", "ct", str(tmp_path / "ref")],
                   env=env, cwd=repo, check=True)
    jobs = (tmp_path / "jobs").read_text().splitlines()
    assert [row.split()[:2] for row in jobs] == [["convert", "calo_track"], ["prepare", "calo_track"]]
    assert "calo_track_ct" in jobs[0] and "--dependency=afterok:1" in jobs[1]
    assert (tmp_path / "outputs/split_inputs/ct/della_roots.txt").read_bytes() == roots.read_bytes()


def test_topology_invariant_to_scale_angle_origin_and_padding():
    x = torch.tensor([[[115., .5, 3.12, .02, 2., 1., 211.],
                       [40., .63, -3.13, -.02, -1., 1., -211.],
                       [37., 1.6, .5, .12, 3., 1., 13.],
                       [0., 0., 0., 0., 0., 0., 0.]]])
    shifted = x.clone()
    shifted[..., 0] *= 27.
    shifted[..., 1] += 1.3
    shifted[..., 2] = torch.remainder(shifted[..., 2] + .7 + math.pi, 2 * math.pi) - math.pi
    prep = TopologyPFPreProcessor().eval()
    torch.testing.assert_close(prep(x), prep(shifted), atol=1e-6, rtol=1e-6)
    assert not prep(shifted)[0, -1].any()
    assert prep(x)[0, 1, 2].abs() < .05  # phi wrap at +/-pi
    assert prep(x)[0, 2, 0] == 0  # only candidate in the outer region
    assert not prep(torch.zeros_like(x)).any()


def test_topology_checkpoint_cannot_silently_load_as_standard_pf():
    topology = HLTContrastiveModel(3, embed_size=8, num_tokens=4, num_heads=2, num_layers=1,
                                   dim_ff=12, pf_input_mode="topology_v1")
    standard = HLTContrastiveModel(3, embed_size=8, num_tokens=4, num_heads=2, num_layers=1, dim_ff=12)
    with pytest.raises(RuntimeError, match="topology_v1"):
        standard.load_state_dict(topology.state_dict())


def test_hardness_probe_has_frozen_fit_and_does_not_change_physics_weights():
    train = np.array([[0.], [1.], [2.]])
    fit = fit_probe(train, 4. + train[:, 0] * 2, np.array([3., 1., 2.]))
    check = np.array([[3.], [4.], [7.]])
    w = np.array([3., 2., 1.])
    metrics = probe_report(fit, check, 4. + check[:, 0] * 2, w)
    assert metrics["r2"] == pytest.approx(1.)
    assert metrics["effective_events"] == pytest.approx(36. / 14.)
    np.testing.assert_array_equal(w, [3., 2., 1.])


def test_della_launcher_keeps_gpu_partition_unspecified_and_tail_is_opt_in(tmp_path):
    root = Path(__file__).resolve().parents[1]
    repo = tmp_path / "code"
    (repo / "slurm").mkdir(parents=True)
    for name in ("launch_split_inputs.sh", "submit_split_inputs.sbatch"):
        shutil.copy(root / "slurm" / name, repo / "slurm" / name)
    for command in (("init", "-q"), ("add", "slurm"),
                    ("-c", "commit.gpgsign=false", "-c", "user.name=test", "-c", "user.email=test@example.com",
                     "commit", "-qm", "launcher fixture")):
        subprocess.run(["git", *command], cwd=repo, check=True)
    base = tmp_path / "base"
    source = base / "outputs/ttbar-test/finished"
    for path in ("inputs/preparation.json", "checkpoints/ae/checkpoint_ae.pth",
                 "checkpoints/hlt/hlt/nurd/checkpoint_main.pth.tar", "scores/frozen_plan.json",
                 "scores/inference_complete.json", "scores/calibration.npz", "scores/background_check.npz",
                 "scores/ttbar_signal.npz", "evaluation/ttbar_holdout_summary.json"):
        file = source / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("fixture\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    sbatch = bin_dir / "sbatch"
    sbatch.write_text(f"#!{sys.executable}\n" + '''import json, os, sys
from pathlib import Path
p = Path(os.environ["SBATCH_CAPTURE"])
i = len(p.read_text().splitlines()) if p.is_file() else 0
with p.open("a") as f:
    print(json.dumps([os.environ["STAGE"], os.environ["SPLIT_ARM"], sys.argv[1:]]), file=f)
print(500 + i)
''')
    sbatch.chmod(0o755)
    capture = tmp_path / "submissions.jsonl"
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", BASE=str(base), SBATCH_CAPTURE=str(capture))

    def launch(*args):
        return subprocess.run(["bash", "slurm/launch_split_inputs.sh", *args], cwd=repo, env=env,
                              capture_output=True, text=True, timeout=30)

    job = launch("pilot", "latest")
    assert job.returncode == 0, job.stdout + job.stderr
    jobs = [json.loads(line) for line in capture.read_text().splitlines()]
    assert [(stage, arm) for stage, arm, _ in jobs] == [
        ("prepare", "common"), ("train", "standard"), ("score", "standard"), ("report", "standard"),
        ("train", "topology"), ("score", "topology"), ("report", "topology"), ("compare", "common")]
    for stage, _, args in jobs:
        if stage in ("train", "score"):
            assert "--gres=gpu:1" in args and not any(x.startswith("--partition=") for x in args)
    assert "--dependency=afterok:503:506" in jobs[-1][-1]
    assert launch("--add-tail", "pilot").returncode != 0
    complete = base / "outputs/split_inputs/pilot/comparison/comparison.json"
    complete.parent.mkdir()
    complete.write_text("{}\n")
    job = launch("--add-tail", "pilot")
    assert job.returncode == 0, job.stdout + job.stderr
    jobs = [json.loads(line) for line in capture.read_text().splitlines()]
    assert [row[:2] for row in jobs[8:]] == [["train", "topology_double"], ["score", "topology_double"],
                                           ["report", "topology_double"], ["compare", "with_tail"]]
    assert "--dependency=afterok:510" in jobs[-1][-1]
