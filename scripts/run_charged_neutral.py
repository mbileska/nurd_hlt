"""No-ttbar object-view split with a shared AE and classifier fit/validation split."""

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from scripts import evaluate_ttbar_holdout as evaluator
from scripts.convert_background_nanoaod import (CALO_TRACK, CHARGED_IDS, CHARGED_NEUTRAL, DETECTOR_BRANCHES,
                                               NEUTRAL_IDS, TRACK_FIELDS, TRACK_PT_LIMIT)
from scripts.prepare_ttbar_holdout import PROTOCOL, ROLES, prepare as prepare_roles, write_json
from scripts.run_split_inputs import COPY_OPTIONS, comparison_plot, comparison_rows, load_json, split_hashes
from scripts.run_tail_nurd_pilot import finite_report
from train_hlt import build_parser, main as train_hlt
from utils.hlt_targets import derive_target_labels
from utils.hlt_weights import file_sha256, stratified_split_indices, tensor_sha256


def check_conversion(directory):
    if (directory / ".conversion_incomplete").exists():
        raise ValueError("Object-view conversion is incomplete")
    report = load_json(directory / "conversion_report.json")
    view = report.get("input_view", {})
    protocol = view.get("protocol")
    if protocol == CALO_TRACK:
        if (report.get("ok") is not True or tuple(view.get("branches", ())) != DETECTOR_BRANCHES or tuple(view.get("track_fields", ())) != TRACK_FIELDS
                or view.get("track_pt_limit") != TRACK_PT_LIMIT or view.get("track_cap", 0) < 3
                or view.get("calo_shape") != [14, 18] or view.get("calo_transform") != "log1p_et_eta_major"):
            raise ValueError("Unexpected calorimeter/track contract")
    elif (protocol != CHARGED_NEUTRAL or view.get("split_before_any_tensor_cap") is not True
            or view.get("no_original_jets_or_met") is not True or view.get("charged_cap", 0) < 2
            or tuple(view.get("abs_charged_pdg_ids", ())) != CHARGED_IDS
            or tuple(view.get("abs_neutral_pdg_ids", ())) != NEUTRAL_IDS):
        raise ValueError("Need the raw-ROOT charged/neutral conversion, not converted_v1")
    for name in ("train", "test"):
        if load_json(directory / name / "sample.json")["metadata"].get("input_view") != protocol:
            raise ValueError("Conversion and sample manifests disagree about the input views")
    return view


def population_stats(sample, rows, weight, cap, detector=False):
    """Audit only fit/selection-validation QCD; never filter the actual dataset."""
    w = np.asarray(weight[rows], dtype=np.float64)
    # A physical sample can contain zero-weight events; also report raw counts.
    def subset(mask):
        selected = w[mask]
        sw, sw2 = selected.sum(), np.square(selected).sum()
        return {"events": int(mask.sum()), "raw_fraction": float(mask.mean()),
                "physics_fraction": float(sw / w.sum()) if w.sum() > 0 else 0.,
                "weighted_ESS": float(sw**2 / sw2) if sw2 > 0 else 0.}
    if detector:
        t, a, clipped = (sample[name].numpy()[rows] for name in ("track_count", "calo_nonzero", "track_clipped"))
        return {"all": subset(t >= 0), "tracks_empty": subset(t == 0), "calo_empty": subset(a == 0),
                "tracks_at_most_2": subset(t <= 2), "calo_at_most_2": subset(a <= 2),
                "both_gt_2": subset((t > 2) & (a > 2)), "tracks_truncated": subset(t > cap),
                "track_pt_clipped": subset(clipped > 0),
                "weighted_track_count_retention": float(np.dot(w, np.minimum(t, cap)) / max(np.dot(w, t), 1e-30))}
    n, c, u = (sample[name].numpy()[rows] for name in ("neutral_count", "charged_count", "excluded_count"))
    stats = {"all": subset(np.ones(len(rows), dtype=bool)), "neutral_empty": subset(n == 0),
             "charged_empty": subset(c == 0), "neutral_at_most_2": subset(n <= 2), "charged_at_most_2": subset(c <= 2),
             "both_gt_2": subset((n > 2) & (c > 2)), "charged_truncated": subset(c > cap),
             "has_excluded_id": subset(u > 0)}
    original = np.dot(w, sample["charged_pt_sum"].numpy()[rows].astype(np.float64))
    excluded = np.dot(w, sample["excluded_pt_sum"].numpy()[rows].astype(np.float64))
    neutral = np.dot(w, sample["neutral_pt_sum"].numpy()[rows].astype(np.float64))
    kept = sum(np.dot(w[i:i + 2048], sample["pf"][rows[i:i + 2048], :, 0].numpy().sum(1, dtype=np.float64))
               for i in range(0, len(rows), 2048))
    stats["weighted_charged_pt_retention"] = float(kept / original) if original > 0 else 0.
    stats["weighted_excluded_scalar_pt_fraction"] = float(excluded / (original + neutral + excluded)) if (original + neutral + excluded) > 0 else 0.
    return stats


def validate_training_views(sample, cap):
    if sample["pf"].shape[1:] != (cap, 7) or sample["obj"].shape[1:] != (23, 4):
        raise ValueError("Incorrect charged/neutral tensor shapes")
    active_ids = torch.tensor(CHARGED_IDS)
    size = len(sample["label"])
    for i in range(0, size, 4096):
        s = slice(i, i + 4096)
        pf, obj = sample["pf"][s], sample["obj"][s]
        active = pf[..., 0] > 0
        if (not torch.isfinite(pf).all() or not torch.isfinite(obj).all() or torch.any(obj < 0.)
                or not torch.isin(pf[..., 6][active].abs(), active_ids).all() or torch.any(pf[~active] != 0.)
                or not torch.equal(active.sum(1), sample["charged_count"][s].clamp(max=cap).long())
                or not torch.equal((obj > 0).any(dim=(1, 2)), sample["neutral_count"][s] > 0)
                or not torch.allclose(torch.expm1(obj.double()).sum((1, 2)),
                                      sample["neutral_pt_sum"][s].double(), rtol=2e-6, atol=1e-7)):
            raise ValueError(f"Input views fail consistency checks at background-training rows {s}")


def validate_detector_views(sample, cap):
    if sample["pf"].shape[1:] != (cap, 7) or sample["obj"].shape[1:] != (63, 4):
        raise ValueError("Incorrect track or calorimeter dimensions")
    for i in range(0, len(sample["label"]), 2048):
        s = slice(i, i + 2048)
        tracks, et = sample["pf"][s], torch.expm1(sample["obj"][s].double())
        pt, counts = tracks[..., 0], sample["track_count"][s]
        if (not torch.isfinite(tracks).all() or not torch.isfinite(et).all()
                or torch.any(pt < 0) or torch.any(pt > TRACK_PT_LIMIT) or torch.any(pt[:, 1:] > pt[:, :-1])
                or torch.any(tracks[pt == 0] != 0) or torch.any(tracks[..., 5:] < 0)
                or not torch.equal((pt > 0).sum(1), counts.clamp(max=cap).long())
                or torch.any(et < 0) or torch.any(et > 1023.001) or torch.any((et - et.round()).abs() > .001)
                or not torch.equal((et > 0).sum((1, 2)), sample["calo_nonzero"][s].long())
                or not torch.equal(et.round().sum((1, 2)), sample["calo_et_sum"][s].double())):
            raise ValueError(f"Detector consistency failure at background training rows {s}")


def prepare(run, converted, source, min_qcd_ess, expected=CHARGED_NEUTRAL):
    view = check_conversion(converted)
    if view["protocol"] != expected:
        raise ValueError("Wrong conversion for requested experiment")
    detector = expected == CALO_TRACK
    cap = view["track_cap" if detector else "charged_cap"]
    previous = load_json(source / "inputs/preparation.json")
    if previous["protocol"] != PROTOCOL or previous.get("charged_neutral_input_view") or previous.get("calo_track_input_view"):
        raise ValueError("Reference must be an original no-ttbar run")
    reference_plan = load_json(source / "scores/frozen_plan.json")
    previous_model = source / "checkpoints/hlt/hlt/nurd/checkpoint_main.pth.tar"
    if reference_plan["protocol"] != PROTOCOL or reference_plan["model_sha256"] != file_sha256(previous_model):
        raise ValueError("Reference plan and classifier disagree")
    reference = torch.load(previous_model, map_location="cpu", weights_only=False)
    cfg = reference["config"]
    if (not reference["nurd_active"] or cfg.get("target_scheme") != "decay8" or cfg.get("warm_start_ckpt")
            or cfg.get("exclude_labels") or cfg.get("max_events", -1) != -1):
        raise ValueError("Reference classifier must be the original no-ttbar single NURD")
    defaults = vars(build_parser().parse_args(["--data", "unused", "--ae_ckpt", "unused"]))
    options = {k: cfg.get(k, defaults[k]) for k in COPY_OPTIONS}
    inputs = run / "inputs"
    prepare_roles(converted, inputs, previous["seed"], previous["calibration_fraction_of_outer_background_train"],
                  validated_object_views=True)
    # Use the serialized representation on both sides (JSON keys are strings).
    prep = load_json(inputs / "preparation.json")
    for role in ROLES:
        for key in ("events", "event_id_sha256", "weight_sha256", "parents", "categories"):
            if prep["roles"][role][key] != previous["roles"][role][key]:
                raise ValueError(f"New object views changed the prior {role} {key}; refusing to train")
    prep["calo_track_input_view" if detector else "charged_neutral_input_view"] = view
    write_json(inputs / "preparation.json", prep)
    sample, w, _ = evaluator.read_role(inputs, prep, "background_train")
    (validate_detector_views if detector else validate_training_views)(sample, cap)
    targets, _ = derive_target_labels(sample, "decay8")
    tr, va = stratified_split_indices(targets, options["val_split"], options["manualSeed"], torch.from_numpy(w))
    split = {"train_indices": tensor_sha256(tr), "validation_indices": tensor_sha256(va)}
    if split != split_hashes(reference):
        raise ValueError("Inner split differs from the reference no-ttbar encoder")
    stats = {}
    for role, rows in (("fit", tr.numpy()), ("validation", va.numpy())):
        if set(targets[rows][torch.from_numpy(w[rows]) > 0].tolist()) != {0, 1, 3, 4, 5, 6, 7}:
            raise ValueError(f"Missing a positive-weight decay class in {role}")
        q = rows[sample["label"].numpy()[rows] == 1]
        stats[role] = population_stats(sample, q, w, cap, detector)
    passed = min(stats["fit"]["both_gt_2"]["weighted_ESS"], stats["validation"]["both_gt_2"]["weighted_ESS"]) >= min_qcd_ess
    warnings = [f"{role}: {view_name} has at most 2 inputs in {100 * s[view_name + '_at_most_2']['physics_fraction']:.2f}% of QCD weight"
                for role, s in stats.items() for view_name in (("tracks", "calo") if detector else ("charged", "neutral"))
                if s[view_name + "_at_most_2"]["physics_fraction"] > .5]
    if detector:
        for role, values in stats.items():
            for key in ("track_pt_clipped", "tracks_truncated"):
                if values[key]["physics_fraction"] > .01:
                    warnings.append(f"{role}: {key} exceeds 1% of weighted QCD")
            if values["weighted_track_count_retention"] < .95:
                warnings.append(f"{role}: retained less than 95% of weighted QCD tracks")
    write_json(run / "view_audit.json", {"input_view": view, "status": "pass" if passed else "fail", "QCD": stats, "warnings": warnings,
               "gate_min_QCD_ESS_with_more_than_2_candidates_in_both_views": min_qcd_ess,
               "no_empty_events_removed": True, "checking_and_signal_features_not_used": True})
    if not passed:
        raise ValueError("Insufficient QCD ESS with both views populated: see view_audit.json")
    artifacts = ["preparation.json", *(f"{role}/{file}" for role in ROLES for file in ("sample.json", "rows.npy", "weights.npz"))]
    write_json(run / "contract.json", {"reference": str(source), "training": options, "split": split, "protocol": expected,
        "acceptance": reference_plan["A_target_original_full_background"], "minimums": reference_plan["minimums"],
        "input_artifact_sha256": {name: file_sha256(inputs / name) for name in artifacts}})


def check_contract(run):
    c = load_json(run / "contract.json")
    if (load_json(run / "view_audit.json")["status"] != "pass"
            or any(file_sha256(run / "inputs" / name) != digest for name, digest in c["input_artifact_sha256"].items())):
        raise ValueError("No passing audit or a frozen manifest, row map, or weight file was modified")
    return c


def model_path(run, name="charged_neutral"):
    return run / "checkpoints/hlt/hlt" / name / "checkpoint_main.pth.tar"


def ae_path(run):
    return run / "checkpoints/ae/checkpoint_ae.pth"


def train_ae(run, epochs, batch_size):
    c = check_contract(run)
    data = run / "inputs/background_train"
    options = dict(data=data / "sample.json", gen_weight_path=data / "weights.npz", generator_weight_scope="all_events",
                   ae_weighting_scheme="physics", manualSeed=c["training"]["manualSeed"], val_split=c["training"]["val_split"],
                   epochs=epochs, batch_size=batch_size, local_testing=1, output_dir=ae_path(run).parent)
    script = Path(__file__).resolve().parents[1] / "train_ae.py"
    subprocess.run([sys.executable, str(script), "--shared_decay_split",
                    *[token for k, v in options.items() for token in (f"--{k}", str(v))]], cwd=run, check=True)


def train(run, commit):
    c = check_contract(run)
    data = run / "inputs/background_train"
    ae = torch.load(ae_path(run), map_location="cpu", weights_only=False)
    split = ae["split"]
    if (split.get("strategy") != "shared_decay_weight_balanced"
            or {k: tensor_sha256(split[k]) for k in c["split"]} != c["split"]):
        raise ValueError("AE did not use the frozen shared fit/validation split")
    detector = c.get("protocol", CHARGED_NEUTRAL) == CALO_TRACK
    name = "calo_track" if detector else "charged_neutral"
    args = dict(c["training"], data=data / "sample.json", gen_weight_path=data / "weights.npz", ae_ckpt=ae_path(run),
                local_testing=1, exp_name=name, code_commit=commit,
                pf_input_mode="tracks_v1" if detector else "topology_v1", checkpoint_every=5)
    if model_path(run, name).parent.exists():
        raise FileExistsError(model_path(run, name).parent)
    os.chdir(run)
    train_hlt([token for k, v in args.items() for token in (f"--{k}", str(v))])


def score(run, args):
    c = check_contract(run)
    detector = c.get("protocol", CHARGED_NEUTRAL) == CALO_TRACK
    p = model_path(run, "calo_track" if detector else "charged_neutral")
    payload = torch.load(p, map_location="cpu", weights_only=False)
    if (split_hashes(payload) != c["split"] or payload["config"].get("pf_input_mode") != ("tracks_v1" if detector else "topology_v1")
            or any(payload["config"].get(k) != v for k, v in c["training"].items())):
        raise ValueError("Classifier does not match frozen preparation")
    evaluator.score(argparse.Namespace(inputs=run / "inputs", ae=ae_path(run), model=p, output=run / "scores",
        batch_size=args.batch_size, device=args.device, minimums=c["minimums"], acceptance=c["acceptance"],
        code_commit=args.commit, charged_neutral=not detector, calo_track=detector))


def report(run, kde_grid=48):
    scores, output = run / "scores", run / "evaluation"
    evaluator.report(argparse.Namespace(scores=scores, output=output, kde_grid=kde_grid, injections=evaluator.DEFAULT_INJECTIONS))
    frozen = load_json(scores / "frozen_plan.json")
    data = [evaluator.load_npz(scores / f"{role}.npz") for role in ("calibration", "background_check", "ttbar_signal")]
    name = "calo_track" if frozen.get("calo_track_input_view") else "charged_neutral"
    rows = finite_report(list(comparison_rows(name, frozen, *data)))
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (output / "matched_acceptance.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "matched_acceptance.json", {"rows": rows,
               "acceptance_denominator": "original uncut physics-weighted background (same for all methods)",
               "signal_efficiency_denominator": "all original ttbar checking events (physics-weighted)",
               "scope": "Exploratory reused MC checking split. No scores or cuts tuned on checking or ttbar."})
    comparison_plot(rows, output / "matched_acceptance_comparison.png")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("prepare", "ae", "train", "score", "report"))
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--converted", type=Path)
    p.add_argument("--calo-track", action="store_true")
    p.add_argument("--min-qcd-ess", type=float, default=100.)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--ae-epochs", type=int, default=100)
    p.add_argument("--commit", default="")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    a = p.parse_args()
    if (a.phase == "prepare" and (not a.source or not a.converted)) or min(a.threads, a.batch_size, a.ae_epochs) < 1 or not 0 < a.min_qcd_ess < np.inf:
        p.error("prepare needs --source and --converted; positive finite thresholds and thread/batch counts required")
    run = a.run.resolve(strict=True)
    torch.set_num_threads(a.threads)
    with threadpool_limits(a.threads):
        if a.phase == "prepare":
            prepare(run, a.converted.resolve(strict=True), a.source.resolve(strict=True), a.min_qcd_ess,
                    CALO_TRACK if a.calo_track else CHARGED_NEUTRAL)
        elif a.phase == "ae":
            train_ae(run, a.ae_epochs, 4096)
        elif a.phase == "train":
            train(run, a.commit)
        elif a.phase == "score":
            score(run, a)
        else:
            report(run)


if __name__ == "__main__":
    main()
