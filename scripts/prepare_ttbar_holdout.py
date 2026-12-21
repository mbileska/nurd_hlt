"""Make disjoint train3M background train/calibration/checking and ttbar manifests."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.convert_background_nanoaod import stratified_test_mask
from utils.hlt_data import MANIFEST_FORMAT, load_hlt_sample
from utils.hlt_targets import derive_target_labels
from utils.hlt_weights import load_generator_weights, tensor_sha256

PROTOCOL = "train3m_inclusive_ttbar_holdout_v1"
TTBAR = 2
ROLES = ("background_train", "background_calibration", "background_check", "ttbar_signal")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def disjoint_ids(*ids):
    ids = np.concatenate(ids)
    if ids.ndim != 2 or ids.shape[1] != 4 or len(np.unique(ids, axis=0)) != len(ids):
        raise ValueError("Expected unique composite event IDs across all roles")


def aligned_weights(path, sample):
    weights, meta = load_generator_weights(str(path), sample["label"], sample=sample, weight_scope="all_events")
    if not meta["alignment_verified"] or meta["declared_weight_scope"] != "all_events":
        raise ValueError(f"{path}: expected declared all-event physics weights aligned by event ID")
    return weights.numpy(), meta


def write_view(source, output, sample, weights, rows, role):
    template = json.loads(source.read_text())
    if template["format"] != MANIFEST_FORMAT or "row_indices" in template:
        raise ValueError("Expected the original converted_v1 manifest")
    arrays = {}
    for key, entry in template["arrays"].items():
        entry = {"path": entry} if isinstance(entry, str) else dict(entry)
        entry["path"] = str((source.parent / entry["path"]).resolve())
        arrays[key] = entry
    directory = output / role
    directory.mkdir()
    np.save(directory / "rows.npy", rows, allow_pickle=False)
    metadata = {"protocol": PROTOCOL, "role": role, "source": str(source)}
    if "input_view" in template.get("metadata", {}):
        metadata["input_view"] = template["metadata"]["input_view"]
    write_json(directory / "sample.json", {"format": MANIFEST_FORMAT, "arrays": arrays,
               "row_indices": "rows.npy", "metadata": metadata})
    ids = sample["event_id"].numpy()[rows]
    w = weights[rows]
    np.savez_compressed(directory / "weights.npz", weights=w, event_id=ids, weight_scope="all_events")
    labels = sample["label"].numpy()[rows]
    categories = sample["background_category"].numpy()[rows]
    return {"events": len(rows), "event_id_sha256": tensor_sha256(ids), "weight_sha256": tensor_sha256(w),
            "source_manifest": str(source), "weighted_yield": float(w.sum()),
            "parents": {int(k): int((labels == k).sum()) for k in np.unique(labels)},
            "categories": {int(k): int((categories == k).sum()) for k in np.unique(categories)}}


def prepare(converted, output, seed=42, calibration_fraction=.1, *, validated_object_views=False):
    converted = converted.resolve()
    if not validated_object_views and not (converted / "FULL_VALIDATION_PASSED").is_file():
        raise FileNotFoundError("Expected validated converted_v1 (FULL_VALIDATION_PASSED)")
    paths = {k: converted / k / "sample.json" for k in ("train", "test")}
    samples = {k: load_hlt_sample(path) for k, path in paths.items()}
    for sample in samples.values():
        derive_target_labels(sample, scheme="decay8")
        if set(sample["label"].unique().tolist()) != {0, 1, 2, 3}:
            raise ValueError("Expected all four production parents in each original split")
    weights = {k: aligned_weights(converted / f"weight_{k}.npz", sample)[0] for k, sample in samples.items()}
    disjoint_ids(*(sample["event_id"].numpy() for sample in samples.values()))
    bg = np.flatnonzero(samples["train"]["label"].numpy() != TTBAR)
    cal = stratified_test_mask(samples["train"]["background_category"].numpy()[bg], calibration_fraction, seed)
    signal = samples["test"]["label"].numpy() == TTBAR
    output.mkdir(parents=True, exist_ok=False)
    report = {}
    for role, split, rows in zip(ROLES, ("train", "train", "test", "test"),
                                 (bg[~cal], bg[cal], np.flatnonzero(~signal), np.flatnonzero(signal))):
        report[role] = write_view(paths[split], output, samples[split], weights[split], rows, role)
    document = {"protocol": PROTOCOL, "source": str(converted), "seed": seed,
                "calibration_fraction_of_outer_background_train": calibration_fraction,
                "weights": "Verbatim slices of source per-event physics weights; no renormalization.",
                "train_ttbar_rows_discarded": int(len(samples["train"]["label"]) - len(bg)), "roles": report}
    write_json(output / "preparation.json", document)
    print(json.dumps(document, indent=2), flush=True)
    return document


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--converted", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--calibration-fraction", type=float, default=.1)
    a = p.parse_args()
    prepare(a.converted, a.output, a.seed, a.calibration_fraction)


if __name__ == "__main__":
    main()
