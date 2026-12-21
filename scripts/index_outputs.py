"""Build a categorized symlink browser for existing outputs; do not move runs."""

import argparse
import csv
from pathlib import Path


def group(name):
    n = name.lower()
    if n.startswith("ttbar-test/"):
        return "01-ttbar-rediscovery", "train3M no-ttbar / signal injection"
    if n.startswith("split_inputs/"):
        return "07-split-inputs", "Matched standard PF / relative topology inputs, frozen no-ttbar AE"
    if n.startswith(("double_nurd", "mequinna_double")):
        return "02-double-critic", "Matched single/global + tail critic experiment"
    if any(x in n for x in ("retentions", "top10", "ae_tail", "tail_", "tailplot", "tailprep", "tail_cutstudy", "tailcheck")):
        return "03-ae-tail-studies", "AE preselection / tail-trained model and closure"
    if any(x in n for x in ("audit", "diagnostic", "splitcheck", "random_control", "input_domain", "hardness", "conditional_md", "md_vs_pqcd", "qcd_lambda")) or "_diag" in n:
        return "04-diagnostics", "Sample, score, split, or closure audit"
    if n.startswith("train3m"):
        return "05-train3m-training-and-evals", "New train3M classifier, NURD or SupCon evaluation"
    if n.startswith(("abcd", "engineer_", "legacy_", "old_qcd", "weighted_v", "decay8_lambda1_mequinna")):
        return "06-legacy-and-baselines", "Older reference, baseline or domain-transfer evaluation"
    return "99-unclassified", "Other (original path kept)"


def make_index(root):
    root = root.resolve(strict=True)
    browser = root / "_browse"
    if browser.is_symlink():
        raise ValueError(f"Refusing symlink index directory: {browser}")
    browser.mkdir(exist_ok=True)
    nested = ("ttbar-test", "split_inputs")
    runs = [p for p in root.iterdir() if p.name not in {"_browse", *nested} and p.is_dir()]
    for campaign in nested:
        if (root / campaign).is_dir():
            runs.extend(p for p in (root / campaign).iterdir() if p.is_dir())
    rows = []
    for run in sorted(runs):
        name = run.relative_to(root).as_posix()
        category, description = group(name)
        folder = browser / category
        if folder.is_symlink():
            raise ValueError(f"Refusing symlink category directory: {folder}")
        folder.mkdir(exist_ok=True)
        link = folder / name.replace("/", "--")
        target = Path("../..") / name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(target, target_is_directory=True)
        elif not link.is_symlink() or link.readlink() != target:
            raise FileExistsError(f"Not the expected browser link: {link}")
        rows.append((category, name, description, str(link.relative_to(browser))))
    # This is generated output, never an original run file.
    index = browser / "RUNS.tsv"
    if index.is_symlink():
        raise ValueError(f"Refusing symlink index file: {index}")
    with index.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(("group", "original_path_under_outputs", "description", "browser_link"))
        writer.writerows(sorted(rows))
    print(f"{len(rows)} runs indexed in {browser} (original folders unchanged)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", type=Path)
    make_index(parser.parse_args().outputs)


if __name__ == "__main__":
    main()
