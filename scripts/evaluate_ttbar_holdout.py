"""Freeze background-only ABCD cuts, then score and inject held-out train3M ttbar."""

import argparse
import csv
import gc
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from models.hlt_con import HLTContrastiveModel
from scripts.audit_qcd_abcd_composition import (
    CATEGORY_NAMES, infer_ae_scores, infer_latents, plot_composition, region_codes, region_statistics,
)
from scripts.audit_tail_pilot_split import quantile
from scripts.compare_qcd_score_audit import region_yields
from scripts.plot_ae_tail_eval_suite import render_suite
from scripts.prepare_ttbar_holdout import PROTOCOL, TTBAR, aligned_weights, disjoint_ids, write_json
from scripts.run_tail_nurd_pilot import finite_report, md_reference
from scripts.standard_double_nurd_eval import class_metrics, confusion_plots, probabilities_from_latent, standard_check
from scripts.study_tail_pilot_cuts import finish, recount
from train_hlt import load_ae_checkpoint, validate_ae_training_contract
from utils.hlt_data import load_hlt_sample
from utils.hlt_split_diagnostics import fit_probe, probe_report, weighted_log_correlation
from utils.hlt_targets import DECAY8_NAMES, checkpoint_target_labels
from utils.hlt_weights import file_sha256, sample_signature, tensor_sha256

REGIONS = "ABCD"
PARENT_NAMES = {0: "Z+jets", 1: "QCD", 3: "W+jets"}
DEFAULT_INJECTIONS = (0., 1., 100., 1000., 10000.)
MINIMUMS = (50, 50, 50, 100)


def read_role(inputs, prep, name):
    role = inputs / name
    sample = load_hlt_sample(role / "sample.json")
    w, metadata = aligned_weights(role / "weights.npz", sample)
    view = prep.get("charged_neutral_input_view") or prep.get("calo_track_input_view")
    if view and sample["manifest_metadata"].get("input_view") != view["protocol"]:
        raise ValueError(f"Role {name} is not the frozen input view")
    expected = prep["roles"][name]
    labels = set(sample["label"].unique().tolist())
    correct_labels = {TTBAR} if name == "ttbar_signal" else {0, 1, 3}
    if (labels != correct_labels or len(w) != expected["events"] or w.sum() <= 0
            or tensor_sha256(sample["event_id"]) != expected["event_id_sha256"]
            or tensor_sha256(w) != expected["weight_sha256"]):
        raise ValueError(f"Role {name} disagrees with frozen selection, labels or weight alignment")
    return sample, w, metadata


def select(data, cut):
    if cut is None:
        return data
    mask = data["ae"] >= cut
    return {name: values[mask] for name, values in data.items()}


def choose_cuts(data, full_weight, target, minimums):
    """Search an iso-acceptance curve using only the background calibration mixture."""
    if not len(data["ae"]) or data["weight"].sum() <= 0:
        return {"candidate": None, "eligible_points": 0}
    curve = []
    for x in np.unique(quantile(data["ae"], data["weight"], np.linspace(.05, .99, 95))):
        high = data["ae"] > x
        high_weight = data["weight"][high].sum()
        fraction = target * full_weight / high_weight if high_weight > 0 else np.inf
        if not 0 < fraction < 1:
            curve.append(None)
            continue
        y = quantile(data["md"][high], data["weight"][high], 1 - fraction)
        point, _ = recount(data, float(x), float(y), minimums)
        achieved = point["regions"]["A"]["yield"] / full_weight
        point["A_efficiency_original_full_background"] = achieved
        curve.append(point if point["statistically_valid"] and abs(achieved / target - 1) <= .05 else None)
    candidates = []
    for i in range(1, len(curve) - 1):
        neighbors = curve[i-1:i+2]
        if all(value is not None for value in neighbors):
            objective = np.median([abs(x["predicted_over_observed"] - 1) for x in neighbors])
            candidates.append((objective + curve[i]["ratio_uncertainty"], i))
    candidate = curve[min(candidates)[1]] if candidates else None
    return {"candidate": candidate, "eligible_points": sum(x is not None for x in curve),
            "eligible_neighborhoods": len(candidates)}


def load_models(args, train, meta):
    payload = torch.load(args.model, map_location="cpu", weights_only=False)
    pre = payload["preprocessing"]
    expected_map = {label: i for i, label in enumerate(k for k in DECAY8_NAMES if k != TTBAR)}
    label_map = {int(key): int(value) for key, value in pre["label_map"].items()}
    config = payload["config"]
    if (train.get("manifest_metadata", {}).get("input_view") == "calo_track_v1") != (config.get("pf_input_mode") == "tracks_v1"):
        raise ValueError("ScoutingTrack manifest and model input mode disagree")
    if (pre["target_scheme"] != "decay8" or label_map != expected_map or pre["qcd_label"] != 1
            or config.get("warm_start_ckpt") or config.get("exclude_labels")
            or not payload["nurd_active"] or payload["effective_lambda_info"] <= 0
            or payload["ae_checkpoint_sha256"] != file_sha256(args.ae)):
        raise ValueError("Expected a freshly trained seven-class NURD and its exact AE")
    if (pre["data_signature"] != sample_signature(train)
            or pre["weighting"]["generator"]["effective_physics_weight_sha256"] != meta["effective_physics_weight_sha256"]):
        raise ValueError("Model was not trained on the prepared no-ttbar sample and weights")
    ae, ae_checkpoint = load_ae_checkpoint(str(args.ae), args.device)
    validate_ae_training_contract(ae_checkpoint, pre)
    exposure = ae_checkpoint["weighting"]
    if exposure["scheme"] != "physics" or set(exposure["included_labels"]) != {0, 1, 3}:
        raise ValueError("Expected a fresh physics-weighted AE with no ttbar exposure")
    config_keys = ("embed_size", "latent_dim", "proj_dim", "num_heads", "num_layers", "dim_ff", "linear_dim", "dropout")
    model = HLTContrastiveModel(num_classes=len(label_map), num_tokens=train["pf"].shape[1],
                                pf_input_mode=config.get("pf_input_mode", "standard"),
                                **{key: config[key] for key in config_keys}).to(args.device)
    model.load_state_dict(payload["state_dict_model"])
    model.eval()
    return model, ae, payload


def ht10(sample):
    jets = sample["obj"][:, :10, 0].numpy()
    return np.where(jets >= 30., jets, 0.).sum(1)


def pf_occupancy(sample, rows):
    pt = sample["pf"][..., 0]
    return np.concatenate([(pt[part] > 0).sum(1).numpy() for part in torch.as_tensor(rows).split(2048)])


def score_role(sample, w, model, ae, payload, reference, args, signal=False, cached_ae=None):
    rows = torch.arange(len(w))
    ae_scores = (infer_ae_scores(ae, payload["ae_scaler"], sample, rows, args.device, 4096)
                 if cached_ae is None else cached_ae)
    z = infer_latents(model, sample, rows, args.device, args.batch_size)
    mean, whitening = reference["mean"], reference["whitening"]
    md = np.square((z - mean) @ whitening).sum(1)
    if not np.isfinite(ae_scores).all() or not np.isfinite(md).all():
        raise ValueError("Nonfinite inference scores; refusing to silently drop rows")
    data = {"ae": ae_scores, "md": md, "weight": w, "latent": z,
            "event_id": sample["event_id"].numpy(), "parent": sample["label"].numpy(),
            "category": sample["background_category"].numpy()}
    if getattr(args, "calo_track", False):
        data.update({k: sample[k].numpy() for k in ("track_count", "calo_nonzero", "calo_et_sum", "track_clipped")})
    elif getattr(args, "charged_neutral", False):
        data.update({k: sample[k].numpy() for k in ("neutral_count", "charged_count", "neutral_pt_sum")})
    else:
        data.update(jet_pt=sample["obj"][:, 0, 0].numpy().copy(), ht10=ht10(sample))
    if getattr(args, "frozen_ae_threshold", None) is not None:
        data["pf_occupancy"] = pf_occupancy(sample, rows)
    if not signal:
        data["label"] = checkpoint_target_labels(sample, payload["preprocessing"]).numpy()
        data["probabilities"] = probabilities_from_latent(z, payload)
    return data


def frozen_ae_scores(args, role, sample, weight):
    cached = getattr(args, "frozen_ae_cache", None)
    if cached is None:
        return None
    path = cached / f"{role}.npz"
    if file_sha256(path) != args.frozen_ae_cache_hashes[path.name]:
        raise ValueError(f"Changed source AE score cache for {role}")
    with np.load(path, allow_pickle=False) as data:
        if (not np.array_equal(data["event_id"], sample["event_id"].numpy())
                or not np.array_equal(data["weight"], weight)):
            raise ValueError(f"Source AE scores do not match {role} event IDs and physics weights")
        scores = data["ae"]
    if scores.shape != weight.shape:
        raise ValueError(f"Source AE scores have the wrong shape for {role}")
    return scores


def additional_working_points(calibration, ae_cuts, acceptance, minimums, one_axis_names):
    total = float(calibration["weight"].sum())
    additional_plans, one_axis_cuts = {}, {}
    subsets = {name: select(calibration, cut) for name, cut in ae_cuts.items()}
    for target in sorted({.5 * acceptance, acceptance, 2 * acceptance}):
        if not 0 < target < 1:
            continue
        key = str(target)
        if target != acceptance:
            additional_plans[key] = {name: choose_cuts(data, total, target, minimums) for name, data in subsets.items()}
        cuts = {}
        for name, data in subsets.items():
            denominator = data["weight"].sum()
            fraction = target * total / denominator if denominator > 0 else np.inf
            cuts[name] = {axis: float(quantile(data[axis], data["weight"], 1 - fraction))
                          for axis in one_axis_names} if 0 < fraction < 1 else {}
        one_axis_cuts[key] = cuts
    return {"additional_plans": additional_plans, "one_axis_cuts": one_axis_cuts}


def score(args):
    prep = json.loads((args.inputs / "preparation.json").read_text())
    charged_neutral = getattr(args, "charged_neutral", False)
    calo_track = getattr(args, "calo_track", False)
    object_split = charged_neutral or calo_track
    if (prep["protocol"] != PROTOCOL or charged_neutral != bool(prep.get("charged_neutral_input_view"))
            or calo_track != bool(prep.get("calo_track_input_view")) or (calo_track and charged_neutral)
            or (object_split and getattr(args, "frozen_ae_threshold", None) is not None)):
        raise ValueError("Wrong preparation protocol")
    if args.output.exists():
        raise FileExistsError(args.output)
    train, w, meta = read_role(args.inputs, prep, "background_train")
    model, ae, payload = load_models(args, train, meta)
    pre = payload["preprocessing"]
    fit = pre["split"]["train_indices"].numpy()
    together = np.r_[fit, pre["split"]["validation_indices"].numpy()]
    if not np.array_equal(np.sort(together), np.arange(len(w))):
        raise ValueError("Checkpoint split must partition the new background training manifest")
    fit = fit[train["label"].numpy()[fit] == 1]
    print(f"Fitting weighted MD once on {len(fit):,} model-training QCD rows", flush=True)
    frozen_ae_threshold = getattr(args, "frozen_ae_threshold", None)
    probes = None
    if frozen_ae_threshold is None:
        mean, whitening = md_reference(model, train, fit, w, args.device, args.batch_size)
    else:
        z = infer_latents(model, train, torch.as_tensor(fit), args.device, args.batch_size)
        weights = w[fit] / w[fit].sum()
        mean = (z * weights[:, None]).sum(0)
        delta = z - mean
        values, vectors = np.linalg.eigh((delta * weights[:, None]).T @ delta)
        whitening = vectors / np.sqrt(np.maximum(values, 1e-6))
        targets = {"log1p_ht10": np.log1p(ht10(train)[fit]),
                   "log1p_pf_occupancy": np.log1p(pf_occupancy(train, fit))}
        probes = {name: fit_probe(z, target, weights) for name, target in targets.items()}
    reference = {"mean": mean, "whitening": whitening}
    train_ids = train["event_id"].numpy().copy()
    del train, w
    gc.collect()
    cal, w, _ = read_role(args.inputs, prep, "background_calibration")
    calibration = score_role(cal, w, model, ae, payload, reference, args,
                             cached_ae=frozen_ae_scores(args, "calibration", cal, w))
    del cal, w
    disjoint_ids(train_ids, calibration["event_id"])
    ae_cuts = {"full": None, "ae_top10": (float(quantile(calibration["ae"], calibration["weight"], .9))
                                          if frozen_ae_threshold is None else frozen_ae_threshold)}
    total = float(calibration["weight"].sum())
    plans = {k: choose_cuts(select(calibration, cut), total, args.acceptance, args.minimums) for k, cut in ae_cuts.items()}
    args.output.mkdir(parents=True, exist_ok=False)
    frozen = {"protocol": PROTOCOL, "working_point_selection": "Background-only calibration; stable iso-acceptance neighborhood.",
              "A_target_original_full_background": args.acceptance, "minimums": args.minimums,
              "AE_thresholds": ae_cuts, "plans": plans, "reference": {k: v.tolist() for k, v in reference.items()},
              "calibration_events": len(calibration["ae"]), "minimums_measure": "weighted ESS in each region",
              "signal_and_checking_used_for_cut_selection": False, "selected_epoch": payload["epoch"],
              "class_names": pre["target_class_names"], "ae_sha256": file_sha256(args.ae),
              "model_sha256": file_sha256(args.model), "code_commit": args.code_commit}
    if probes is not None or object_split:
        axes = ("ae", "md") if object_split else ("ae", "md", "ht10")
        frozen.update(additional_working_points(calibration, ae_cuts, args.acceptance, args.minimums, axes),
                      pf_input_mode=payload["config"].get("pf_input_mode", "standard"),
                      tail_lambda_info=payload["config"].get("tail_lambda_info", 0.),
                      selected_validation_metrics=payload["validation_metrics"])
    if probes is not None:
        frozen.update(AE_threshold_source="reused_ttbar_holdout", QCD_training_probes=probes)
    if object_split:
        cut = ae_cuts["ae_top10"]
        key = "calo_track_input_view" if calo_track else "charged_neutral_input_view"
        frozen[key] = prep[key]
        frozen.update(AE_threshold_source="physics_weighted_background_calibration_90th_percentile",
                      AE_tail_calibration_weighted_retention=float(calibration["weight"][calibration["ae"] >= cut].sum() / total),
                      AE_tail_calibration_weighted_tie_fraction=float(calibration["weight"][calibration["ae"] == cut].sum() / total))
    write_json(args.output / "frozen_plan.json", finite_report(frozen))
    np.savez_compressed(args.output / "calibration.npz", **calibration)
    print("Frozen plan saved. Opening outer checking and ttbar roles now.", flush=True)
    ids = [train_ids, calibration["event_id"]]
    for role in ("background_check", "ttbar_signal"):
        sample, w, _ = read_role(args.inputs, prep, role)
        ids.append(sample["event_id"].numpy().copy())
        print(f"Scoring {role}: {len(w):,} rows", flush=True)
        data = score_role(sample, w, model, ae, payload, reference, args, signal=role == "ttbar_signal",
                          cached_ae=frozen_ae_scores(args, role, sample, w))
        np.savez_compressed(args.output / f"{role}.npz", **data)
        del sample, w, data
        gc.collect()
    disjoint_ids(*ids)
    paths = ("calibration.npz", "background_check.npz", "ttbar_signal.npz", "frozen_plan.json")
    write_json(args.output / "inference_complete.json", {"protocol": PROTOCOL,
               "sha256": {name: file_sha256(args.output / name) for name in paths}})


def region_stats(data, point):
    _, counts, w2, raw = region_yields(data["ae"], data["md"], data["weight"], point["ae_cut"], point["md_cut"])
    return {region: {"yield": float(y), "sumw2": float(z), "raw_count": int(n),
                     "effective_count": float(y**2 / z) if z > 0 else 0.}
            for region, y, z, n in zip(REGIONS, counts, w2, raw)}


def injection_table(bkg, sig, scales, kappa):
    """Asimov weighted yields, not fitted significance; calculate CR absorption explicitly."""
    b = np.array([bkg[r]["yield"] for r in REGIONS])
    s = np.array([sig[r]["yield"] for r in REGIONS])
    def estimate(n):
        return n[1] * n[2] / n[3] if n[3] > 0 else np.nan
    b_pred = estimate(b)
    rows = []
    for mu in sorted(set(scales)):
        n = b + mu * s
        pred = estimate(n)
        signal_a = mu * s[0]
        absorbed = pred - b_pred
        rows.append({"signal_scale": mu, **{r: float(n[i]) for i, r in enumerate(REGIONS)},
                     **{f"S_over_B_{r}": mu * s[i] / b[i] if b[i] > 0 else None for i, r in enumerate(REGIONS)},
                     "true_signal_A": signal_a, "raw_ABCD_predicted_A": pred,
                     "raw_excess_A": n[0] - pred, "raw_excess_over_background_only": signal_a - absorbed,
                     "kappa_corrected_predicted_A": kappa * pred,
                     "kappa_corrected_excess_A": n[0] - kappa * pred,
                     "kappa_corrected_excess_over_background_only": signal_a - kappa * absorbed,
                     "net_recovered_signal_fraction": (signal_a - kappa * absorbed) / signal_a if signal_a > 0 else None})
    return rows


def plot_kinematics(cal, check, output):
    """Compare the same calibration/checking QCD kinematics on common bins."""
    if any(not np.any((data["category"] == 0) & (data["weight"] > 0)) for data in (cal, check)):
        return
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for col, (key, title) in enumerate((("jet_pt", "Leading jet pT"), ("ht10", "HT10 (jets ≥ 30 GeV)"))):
        pools = [data[key][data["category"] == 0] for data in (cal, check)]
        xmax = max(float(np.quantile(x, .99)) for x in pools)
        bins = np.linspace(0., max(xmax, 1.), 42)
        for data, values, role in zip((cal, check), pools, ("calibration", "checking")):
            mask = data["category"] == 0  # 15–50 GeV generator QCD bin
            for row, w in enumerate((np.ones(len(values)), data["weight"][mask])):
                n = np.histogram(np.clip(values, bins[0], bins[-1]), bins, weights=w)[0]
                axes[row, col].stairs(n / n.sum(), bins, label=role)
                axes[row, col].set(xlabel=f"{title} [GeV]", ylabel="Normalized " + ("raw counts" if row == 0 else "physics yield"))
                axes[row, col].legend()
    fig.suptitle("15–50 GeV generator QCD; identical bins, overflow in last bin")
    finish(fig, output / "qcd_reco_kinematics.png")

    # Reco HT boundaries and common score plotting range come from calibration.
    roles = [{k: value[d["category"] == 0] for k, value in d.items()} for d in (cal, check)]
    reference = roles[0]
    ht_edges = np.r_[-np.inf, np.unique(quantile(reference["ht10"], reference["weight"], [1/3, 2/3])), np.inf]
    if len(ht_edges) < 4:
        return  # fewer than three distinct HT slices
    bins = []
    for key in ("ae", "md"):
        lo, hi = quantile(reference[key], reference["weight"], [.001, .999])
        if not 0 < lo < hi:
            return
        bins.append(np.geomspace(lo, hi, 41))
    fig, axs = plt.subplots(2, 3, figsize=(13, 8))
    for row, data in enumerate(roles):
        for col, (lo, hi) in enumerate(zip(ht_edges, ht_edges[1:])):
            mask = (data["ht10"] >= lo) & (data["ht10"] < hi)
            w = data["weight"][mask]
            hist, _, _ = np.histogram2d(*(np.clip(data[k][mask], edge[0], edge[-1]) for k, edge in zip(("ae", "md"), bins)),
                                       bins=bins, weights=w)
            ax = axs[row, col]
            if w.sum() > 0:
                ax.pcolormesh(*bins, (hist / w.sum()).T, cmap="viridis", vmin=0, vmax=.03)
            ax.set(xscale="log", yscale="log", xlabel="AE loss", ylabel="QCD MD²",
                   title=f"{('Calibration', 'Checking')[row]}: {lo:g} ≤ HT10 < {hi:g}")
    fig.suptitle("15–50 GeV generator QCD: physics-weighted shape in fixed reconstructed HT10 slices")
    finish(fig, output / "qcd_ae_md_by_ht10.png")


def plot_injections(table, output):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for selection in dict.fromkeys(row["selection"] for row in table):
        rows = [r for r in table if r["selection"] == selection and r["signal_scale"] > 0]
        x = [r["signal_scale"] for r in rows]
        axes[0].plot(x, [r["kappa_corrected_excess_over_background_only"] for r in rows], "o-", label=f"{selection}: recovered")
        axes[0].plot(x, [r["true_signal_A"] for r in rows], "--", label=f"{selection}: injected in A")
        axes[1].plot(x, [np.nan if r["net_recovered_signal_fraction"] is None else r["net_recovered_signal_fraction"] for r in rows],
                     "o-", label=selection)
    axes[1].axhline(1, color="black", ls="--")
    for ax, ylabel in zip(axes, ("Change in A excess (weighted yield)", "Recovered / injected yield in A")):
        ax.set(xscale="log", xlabel="ttbar scale (1 = nominal)", ylabel=ylabel)
        ax.legend()
    axes[0].set_yscale("symlog", linthresh=.001)
    fig.suptitle("Fixed calibration κ; background-only offset subtracted (simulation diagnostic)")
    finish(fig, output / "injection_recovery.png")


def load_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def report(args):
    done = json.loads((args.scores / "inference_complete.json").read_text())
    if done["protocol"] != PROTOCOL or any(file_sha256(args.scores / name) != digest for name, digest in done["sha256"].items()):
        raise ValueError("Invalid, incomplete or changed frozen score cache")
    frozen = json.loads((args.scores / "frozen_plan.json").read_text())
    cal, check, signal = (load_npz(args.scores / f"{name}.npz") for name in ("calibration", "background_check", "ttbar_signal"))
    args.output.mkdir(parents=True, exist_ok=False)
    names = {int(k): v for k, v in frozen["class_names"].items()}
    reference = {k: np.asarray(v) for k, v in frozen["reference"].items()}
    results, table = {}, []
    for selection, ae_cut in frozen["AE_thresholds"].items():
        bg, sig = select(check, ae_cut), select(signal, ae_cut)
        plan = frozen["plans"][selection]
        point = plan["candidate"]
        closure, grid = standard_check(bg, plan, frozen["minimums"], check["weight"].sum())
        if closure["working_point"] is not None:
            checking_point = closure["working_point"]
            checking_point["A_efficiency_original_full_background"] = checking_point.pop("A_efficiency_original_full_QCD")
            checking_point["selection_source"] = "frozen_background_only_calibration_cuts"
        closure = finite_report(closure)
        folder = args.output / selection
        folder.mkdir()
        np.savez_compressed(folder / "closure_grid.npz", **grid)
        plot_report = {"scans": {"tail": closure}, "plot_context": {
            "population": f"{selection} held-out non-ttbar", "point_label": "Frozen background-only cuts",
            "scan_point_label": "Frozen background-only cuts", "scan_title": "Checking ABCD scan (descriptive only)",
            "scan_xlabel": "Checking background AE percentile", "scan_ylabel": "Checking background MD percentile",
            "efficiency_xlabel": "A / selected background weighted yield", "signal_name": "ttbar", "signal_unit_weights": False}}
        metrics = class_metrics(bg["label"], bg["probabilities"], bg["weight"], len(names))
        render_suite(bg, names, plot_report, grid, reference, folder / "plots", signal=sig, kde_grid=args.kde_grid)
        confusion_plots(metrics, names, folder / "plots")
        result = {"background_closure": closure, "classification": metrics, "status": "no_valid_calibration_point",
                  "signal_selected_fraction_of_full_outer_test": float(sig["weight"].sum() / signal["weight"].sum())}
        if frozen.get("calo_track_input_view"):
            q = bg["parent"] == 1
            result["QCD_checking_weighted_log1p_correlations"] = {
                f"{x}_vs_{y}": weighted_log_correlation(bg[x][q], bg[y][q], bg["weight"][q])
                for x, y in (("ae", "md"), ("calo_et_sum", "track_count"), ("ae", "track_count"),
                             ("md", "calo_et_sum"), ("ae", "calo_et_sum"), ("md", "track_count"))}
        if frozen.get("charged_neutral_input_view") or frozen.get("calo_track_input_view"):
            result["background_selected_fraction_of_full_outer_test"] = float(bg["weight"].sum() / check["weight"].sum())
        if "QCD_training_probes" in frozen:
            q = bg["parent"] == 1
            result["QCD_checking_hardness_probes"] = {
                f"log1p_{name}": probe_report(frozen["QCD_training_probes"][f"log1p_{name}"],
                    bg["latent"][q], np.log1p(bg[name][q]), bg["weight"][q])
                for name in ("ht10", "pf_occupancy")}
            result["QCD_checking_weighted_log1p_correlations"] = {
                f"{x}_vs_{y}": weighted_log_correlation(bg[x][q], bg[y][q], bg["weight"][q])
                for x, y in (("ae", "md"), ("ae", "ht10"), ("md", "ht10"), ("md", "pf_occupancy"),
                             ("ht10", "pf_occupancy"))}
        if point is not None:
            background, ttbar = (region_stats(dataset, point) for dataset in (bg, sig))
            result.update(status="fixed_cuts_checked", background_by_parent={name: region_stats(
                              {k: v[bg["parent"] == parent] for k, v in bg.items()}, point)
                              for parent, name in PARENT_NAMES.items()},
                          QCD_by_generator_pt_bin={name: region_stats(
                              {k: v[bg["category"] == cat] for k, v in bg.items()}, point)
                              for cat, name in CATEGORY_NAMES.items()},
                          ttbar_regions=ttbar, ttbar_by_decay_category={int(cat): region_stats(
                              {k: v[sig["category"] == cat] for k, v in sig.items()}, point)
                              for cat in np.unique(signal["category"])},
                          ttbar_efficiency_by_region_relative_to_full_test={r: val["yield"] / signal["weight"].sum()
                                                                          for r, val in ttbar.items()})
            qcd = {k: v[bg["parent"] == 1] for k, v in bg.items()}
            qcd_codes = region_codes(qcd["ae"], qcd["md"], point["ae_cut"], point["md_cut"])
            plot_composition(region_statistics(qcd_codes, qcd["weight"], qcd["category"]), folder / "plots/qcd_hard_pt_by_region.png")
            qcd_point, _ = recount(qcd, point["ae_cut"], point["md_cut"], frozen["minimums"])
            kappa = 1. / point["predicted_over_observed"]
            result.update(QCD_only_ratio_at_same_cuts=qcd_point["predicted_over_observed"],
                          QCD_only_ratio_uncertainty=qcd_point["ratio_uncertainty"],
                          calibration_kappa=kappa,
                          injections=injection_table(background, ttbar, args.injections, kappa))
            table.extend({"selection": selection, "checking_point_valid": closure["working_point"]["statistically_valid"],
                          **row} for row in result["injections"])
        write_json(folder / "evaluation_summary.json", finite_report(result))
        results[selection] = result
    if not (frozen.get("charged_neutral_input_view") or frozen.get("calo_track_input_view")):
        plot_kinematics(cal, check, args.output)
    if table:
        with (args.output / "injections.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(finite_report(table))
        plot_injections(table, args.output)
    write_json(args.output / "ttbar_holdout_summary.json", finite_report({**frozen, "results": results,
               "interpretation": "Simulation-only weighted injection; no significance or collision-data claim. "
                                 "Calibration kappa is fixed before checking; excess shifts subtract the mu=0 diagnostic, not a fit."}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("score", "report"))
    for name in ("inputs", "ae", "model", "scores", "output"):
        p.add_argument(f"--{name}", type=Path, required=name == "output")
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--kde-grid", type=int, default=48)
    p.add_argument("--minimums", nargs=4, type=int, default=MINIMUMS)
    p.add_argument("--acceptance", type=float, default=.01)
    p.add_argument("--injections", nargs="+", type=float, default=DEFAULT_INJECTIONS)
    p.add_argument("--code-commit", default="")
    p.add_argument("--frozen-ae-threshold", type=float, default=None)
    a = p.parse_args()
    if a.phase == "score" and not all((a.inputs, a.ae, a.model)):
        p.error("score requires --inputs, --ae, --model")
    if a.phase == "report" and not a.scores:
        p.error("report requires --scores")
    if (min(a.threads, a.batch_size, *a.minimums) < 1 or a.kde_grid < 8 or not 0 < a.acceptance < 1
            or (a.frozen_ae_threshold is not None and not np.isfinite(a.frozen_ae_threshold))
            or not all(np.isfinite(x) and x >= 0 for x in a.injections) or not {0., 1.}.issubset(a.injections)):
        p.error("Invalid inference/statistics settings; injections must include 0 and 1")
    torch.set_num_threads(a.threads)
    with threadpool_limits(a.threads):
        (score if a.phase == "score" else report)(a)


if __name__ == "__main__":
    main()
