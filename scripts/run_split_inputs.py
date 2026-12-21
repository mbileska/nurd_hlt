"""Run and compare matched no-ttbar PF input ablations using a frozen AE."""

import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from scripts import evaluate_ttbar_holdout as evaluate
from scripts.prepare_ttbar_holdout import PROTOCOL, write_json
from scripts.run_tail_nurd_pilot import finite_report
from scripts.study_tail_pilot_cuts import recount
from train_hlt import build_parser, main as train_hlt
from utils.hlt_weights import file_sha256, tensor_sha256


ARMS = {"standard": ("standard", 0.), "topology": ("topology_v1", 0.),
        "topology_double": ("topology_v1", 1.)}
COPY_OPTIONS = """
    generator_weight_scope val_split balance_strata balance_binning balance_clip_quantile
    qcd_label target_scheme ae_batch_size epochs batch_size num_workers lr critic_lr weight_decay
    critic_weight_decay critic_steps nurd_enabled critic_start_epoch critic_warmup_epochs
    lambda_info_ramp_epochs selection_after_ramp critic_shuffle_mode lambda_info contrast_weight
    ce_weight contrast_temp patience min_post_ramp_epochs cosine lr_schedule_epochs embed_size
    latent_dim proj_dim num_heads num_layers dim_ff linear_dim dropout manualSeed
""".split()


def load_json(path):
    return json.loads(path.read_text())


def split_hashes(payload):
    split = payload["preprocessing"]["split"]
    return {k: tensor_sha256(split[k]) for k in ("train_indices", "validation_indices")}


def prepare(run, source):
    ae = source / "checkpoints/ae/checkpoint_ae.pth"
    model = source / "checkpoints/hlt/hlt/nurd/checkpoint_main.pth.tar"
    inputs = source / "inputs"
    old_scores = source / "scores"
    plan_path = old_scores / "frozen_plan.json"
    done = load_json(old_scores / "inference_complete.json")
    prep = load_json(inputs / "preparation.json")
    if prep["protocol"] != PROTOCOL or done["protocol"] != PROTOCOL or file_sha256(plan_path) != done["sha256"][plan_path.name]:
        raise ValueError("Not an intact completed ttbar holdout campaign")
    plan = load_json(plan_path)
    checkpoint = torch.load(model, map_location="cpu", weights_only=False)
    cfg = checkpoint["config"]
    threshold = plan["AE_thresholds"]["ae_top10"]
    ae_hash = file_sha256(ae)
    if (plan["protocol"] != PROTOCOL or plan["ae_sha256"] != ae_hash
            or checkpoint["ae_checkpoint_sha256"] != ae_hash or file_sha256(model) != plan["model_sha256"]
            or not checkpoint["nurd_active"] or cfg.get("warm_start_ckpt") or cfg.get("exclude_labels")
            or cfg.get("max_events", -1) != -1 or cfg.get("pf_input_mode", "standard") != "standard"
            or cfg.get("tail_lambda_info", 0.) != 0. or not np.isfinite(threshold)):
        raise ValueError("Source must be the original full standard-PF single NURD with its evaluated AE")
    defaults = vars(build_parser().parse_args(["--data", "unused", "--ae_ckpt", "unused"]))
    contract = {"source": str(source), "source_model_sha256": plan["model_sha256"],
                "ae": str(ae), "ae_sha256": ae_hash, "inputs": str(inputs),
                "frozen_ae_threshold": threshold, "primary_acceptance": plan["A_target_original_full_background"],
                "minimums": plan["minimums"], "splits": split_hashes(checkpoint), "roles": prep["roles"],
                "frozen_ae_cache_hashes": {name: done["sha256"][name] for name in
                                           ("calibration.npz", "background_check.npz", "ttbar_signal.npz")},
                "training": {k: cfg.get(k, defaults[k]) for k in COPY_OPTIONS}}
    with (run / "contract.json").open("x") as f:
        json.dump(contract, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"Frozen AE={ae}, cut={threshold:.9g}, source={source}", flush=True)


def contract_for(run):
    contract = load_json(run / "contract.json")
    if (file_sha256(contract["ae"]) != contract["ae_sha256"] or
            load_json(Path(contract["inputs"]) / "preparation.json")["roles"] != contract["roles"]):
        raise ValueError("Frozen AE or input manifest preparation changed after submission")
    return contract


def model_path(run, arm):
    return run / "checkpoints/hlt/hlt" / arm / "checkpoint_main.pth.tar"


def train(run, arm, commit):
    c = contract_for(run)
    mode, tail_lambda = ARMS[arm]
    data = Path(c["inputs"]) / "background_train"
    options = dict(c["training"], data=data / "sample.json", gen_weight_path=data / "weights.npz",
                   ae_ckpt=c["ae"], exp_name=arm, local_testing=1, pf_input_mode=mode, code_commit=commit,
                   checkpoint_every=5)
    if tail_lambda:
        options.update(tail_lambda_info=tail_lambda, tail_ae_threshold=c["frozen_ae_threshold"])
    if model_path(run, arm).parent.exists():
        raise FileExistsError(model_path(run, arm).parent)
    os.chdir(run)
    train_hlt([token for key, value in options.items() for token in (f"--{key}", str(value))])
    payload = torch.load(model_path(run, arm), map_location="cpu", weights_only=False)
    if split_hashes(payload) != c["splits"] or payload["ae_checkpoint_sha256"] != c["ae_sha256"]:
        raise ValueError("New model did not use the historical training/validation split and AE")


def score(run, arm, args):
    c = contract_for(run)
    p = model_path(run, arm)
    payload = torch.load(p, map_location="cpu", weights_only=False)
    mode, tail = ARMS[arm]
    cfg = payload["config"]
    if (cfg["pf_input_mode"] != mode or cfg["tail_lambda_info"] != tail or split_hashes(payload) != c["splits"]
            or any(cfg[k] != v for k, v in c["training"].items())):
        raise ValueError("Checkpoint is not a matched arm of the frozen run")
    arguments = argparse.Namespace(inputs=Path(c["inputs"]), ae=Path(c["ae"]), model=p,
                                   output=run / "scores" / arm, batch_size=args.batch_size, device=args.device,
                                   minimums=c["minimums"], acceptance=c["primary_acceptance"], code_commit=args.commit,
                                   frozen_ae_cache=Path(c["source"]) / "scores",
                                   frozen_ae_cache_hashes=c["frozen_ae_cache_hashes"],
                                   frozen_ae_threshold=c["frozen_ae_threshold"])
    evaluate.score(arguments)


def check_one_axis(cal, bg, sig, cut, axis, cal_total, bg_total, signal_total, target):
    def selected(data):
        return data["weight"][data[axis] > cut].sum()
    achieved = selected(cal) / cal_total
    b = selected(bg)
    s = selected(sig)
    return {"calibration_efficiency": achieved, "calibration_matched": abs(achieved / target - 1) <= .05,
            "checking_efficiency": b / bg_total, "ttbar_efficiency": s / signal_total,
            "S_over_B": s / b if b > 0 else None, "threshold": cut}


def comparison_rows(arm, frozen, cal, bg, sig):
    cal_total, bg_total, sig_total = (data["weight"].sum() for data in (cal, bg, sig))
    if min(cal_total, bg_total, sig_total) <= 0:
        raise ValueError("All three roles need positive physics weight")
    targets = {**frozen["additional_plans"], str(frozen["A_target_original_full_background"]): frozen["plans"]}
    for target, plans in sorted(targets.items(), key=lambda row: float(row[0])):
        for selection, cut in frozen["AE_thresholds"].items():
            c, b, s = (evaluate.select(data, cut) for data in (cal, bg, sig))
            point = plans[selection]["candidate"]
            row = {"arm": arm, "selection": selection, "target": float(target), "method": "abcd",
                   "calibration_matched": point is not None, "checking_valid": False}
            if point is not None:
                x, y = point["ae_cut"], point["md_cut"]
                ck, _ = recount(b, x, y, frozen["minimums"])
                mask = (s["ae"] > x) & (s["md"] > y)
                signal_a = float(s["weight"][mask].sum())
                b_a = ck["regions"]["A"]["yield"]
                row.update(calibration_efficiency=point["A_efficiency_original_full_background"],
                           checking_efficiency=b_a / bg_total, checking_valid=ck["statistically_valid"],
                           ttbar_efficiency=signal_a / sig_total, S_over_B=signal_a / b_a if b_a else None,
                           predicted_over_observed=ck["predicted_over_observed"], ratio_error=ck["ratio_uncertainty"],
                           **{f"ESS_{k}": v["effective_count"] for k, v in ck["regions"].items()})
            yield row
            for axis, threshold in frozen["one_axis_cuts"][target][selection].items():
                yield {"arm": arm, "selection": selection, "target": float(target), "method": f"{axis}_only",
                       **check_one_axis(c, b, s, threshold, axis, cal_total, bg_total, sig_total, float(target))}


def comparison_plot(rows, output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    baseline_arm = "standard" if "standard" in arms else arms[0]
    for i, selection in enumerate(("full", "ae_top10")):
        for arm in arms:
            sub = sorted((r for r in rows if r["arm"] == arm and r["selection"] == selection
                          and r["method"] == "abcd" and r["checking_valid"]), key=lambda r: r["target"])
            if not sub:
                continue
            eff = [100 * r["checking_efficiency"] for r in sub]
            axes[i, 0].errorbar(eff, [r["predicted_over_observed"] for r in sub],
                                yerr=[r["ratio_error"] for r in sub], marker="o", capsize=3, label=arm)
            axes[i, 1].plot(eff, [100 * r["ttbar_efficiency"] for r in sub], "o-", label=arm)
        for method in ("ae_only", "md_only", "ht10_only"):
            # Use explicit marker series; matched 1D cuts do not enter closure.
            selected = [r for r in rows if r["arm"] == baseline_arm and r["selection"] == selection
                        and r["method"] == method and r["calibration_matched"]]
            if selected:
                axes[i, 1].plot([100 * r["checking_efficiency"] for r in selected],
                                [100 * r["ttbar_efficiency"] for r in selected], "x--", label=method)
        axes[i, 0].axhline(1, color=".4", linestyle="--")
        axes[i, 0].set_ylabel("ABCD predicted / observed")
        axes[i, 1].set_ylabel("ttbar retained [% of full signal]")
        for j in range(2):
            axes[i, j].set(xlabel="Checking A / original background yield [%]", title=selection)
            axes[i, j].grid(alpha=.25)
            if axes[i, j].get_legend_handles_labels()[0]:
                axes[i, j].legend(fontsize="small")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def compare(run, arms, output):
    contract = contract_for(run)
    rows, reference, probes = [], None, {}
    for arm in arms:
        folder = run / "scores" / arm
        done = load_json(folder / "inference_complete.json")
        if done["protocol"] != PROTOCOL or any(file_sha256(folder / name) != digest for name, digest in done["sha256"].items()):
            raise ValueError(f"Incomplete or modified {arm} scoring cache")
        frozen = load_json(folder / "frozen_plan.json")
        if frozen["ae_sha256"] != contract["ae_sha256"] or frozen["AE_thresholds"]["ae_top10"] != contract["frozen_ae_threshold"]:
            raise ValueError(f"Mismatched frozen AE in {arm}")
        data = [evaluate.load_npz(folder / f"{role}.npz") for role in ("calibration", "background_check", "ttbar_signal")]
        ids = [{k: d[k] for k in ("event_id", "weight", "ae")} for d in data]
        if reference is None:
            reference = ids
        else:
            for left, right in zip(reference, ids):
                if not all(np.array_equal(left[k], right[k]) for k in ("event_id", "weight", "ae")):
                    raise ValueError(f"{arm} was not scored on identical weighted events and AE selection")
        rows.extend(comparison_rows(arm, frozen, *data))
        report = load_json(run / "evaluation" / arm / "ttbar_holdout_summary.json")
        probes[arm] = {selection: {"QCD_checking_hardness_probes": value["QCD_checking_hardness_probes"],
                                   "QCD_checking_weighted_log1p_correlations": value["QCD_checking_weighted_log1p_correlations"],
                                   "classification": value["classification"]}
                       for selection, value in report["results"].items()}
    output.mkdir(exist_ok=False)
    rows = finite_report(rows)
    write_json(output / "comparison.json", {"rows": rows, "probes_and_classification": probes,
               "frozen_AE_threshold": contract["frozen_ae_threshold"],
               "interpretation": "Matched at calibration; checking acceptance can differ. Ratio 1 is ideal. "
                                 "Single-axis selections have no ABCD closure. This is exploratory reused held-out MC."})
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (output / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    comparison_plot(rows, output / "matched_acceptance_comparison.png")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("prepare", "train", "score", "report", "compare"))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--source", type=Path)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--commit", default="")
    p.add_argument("--include-tail", action="store_true")
    a = p.parse_args()
    a.run = a.run.resolve(strict=True)
    torch.set_num_threads(a.threads)
    with threadpool_limits(a.threads):
        if a.phase == "prepare":
            prepare(a.run, a.source.resolve(strict=True))
        elif a.phase == "train":
            train(a.run, a.arm, a.commit)
        elif a.phase == "score":
            score(a.run, a.arm, a)
        elif a.phase == "report":
            evaluate.report(argparse.Namespace(scores=a.run / "scores" / a.arm,
                output=a.run / "evaluation" / a.arm, injections=evaluate.DEFAULT_INJECTIONS, kde_grid=48))
        else:
            compare(a.run, tuple(ARMS) if a.include_tail else ("standard", "topology"),
                    a.run / ("comparison_with_tail" if a.include_tail else "comparison"))


if __name__ == "__main__":
    main()
