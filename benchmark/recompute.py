"""Recompute the AMP Predictor external benchmark from its frozen scores."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent
CUTOFF = 0.5
MAIN = "Main benchmark"
METHODS = ("CNN", "Transformer", "Intersection", "AMP Scanner v2 Feb2020", "ampir 1.1.0 mature")
FILTERS = ("Baseline", "G1", "G1 + G2")


def read_tsv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def load_panel(root):
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    panel = read_tsv(root / "panel.tsv")
    observations = read_tsv(root / "scores.tsv")
    by_id = {row["id"]: row for row in observations}
    if not len(panel) == len(observations) == len(by_id) == len({row["id"] for row in panel}) == 160:
        raise ValueError("Expected 160 uniquely identified records with scores.")
    if set(by_id) != {row["id"] for row in panel}:
        raise ValueError("The score IDs do not match the frozen panel.")
    cohort_counts = provenance["cohort_counts"]
    counts = Counter((row["study"], row["truth"]) for row in panel)
    actual = {name: [counts[name, "1"] + counts[name, "0"], counts[name, "1"], counts[name, "0"]]
              for name in cohort_counts}
    if actual != cohort_counts or sum(counts.values()) != sum(group[0] for group in actual.values()):
        raise ValueError("The cohort or activity counts do not match the frozen panel.")

    records = []
    for row in panel:
        observation = by_id[row["id"]]
        cnn, transformer, scanner, ampir = (
            float(observation[key]) for key in ("cnn", "transformer", "amp_scanner_feb2020", "ampir_mature_1_1_0")
        )
        scores = dict(zip(METHODS, (cnn, transformer, min(cnn, transformer), scanner, ampir), strict=True))
        if not all(math.isfinite(score) and 0 <= score <= 1 for score in scores.values()):
            raise ValueError(f"Invalid score for {row['id']}.")
        if (observation["n_terminal"], observation["c_terminal"]) != ("free", "free"):
            raise ValueError(f"Expected free termini for {row['id']}.")
        charge = float(observation["net_charge_pH7_4"])
        moment = float(observation["eisenberg_moment_100deg"])
        if not math.isfinite(charge) or not math.isfinite(moment):
            raise ValueError(f"Invalid descriptor for {row['id']}.")
        g1 = charge >= 2.0
        records.append(dict(study=row["study"], truth=int(row["truth"]), scores=scores,
                            calls={method: score > CUTOFF for method, score in scores.items()},
                            g1=g1, g1g2=g1 and moment >= 0.20))
    return records, tuple(cohort_counts)



def divide(n, d):
    return n / d if d else None


def confusion(labels, predictions):
    paired = list(zip(labels, predictions, strict=True))
    counts = Counter(paired)
    tp, fp, tn, fn = (counts[p] for p in ((1, True), (0, True), (0, False), (1, False)))
    sensitivity = divide(tp, tp + fn)
    specificity = divide(tn, tn + fp)
    balanced = mean((sensitivity, specificity)) if None not in (sensitivity, specificity) else None
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, sensitivity=sensitivity, specificity=specificity,
                precision=divide(tp, tp + fp), balanced_accuracy=balanced, fpr=divide(fp, tn + fp))


def auc(labels, scores):
    positive, negative = [], []
    for label, score in zip(labels, scores, strict=True):
        (positive if label else negative).append(score)
    if not positive or not negative:
        return None
    # Pairwise interpretation of AUROC, with exact ties worth one half.
    pairwise = sum((p > n) + .5 * (p == n) for p in positive for n in negative)
    return pairwise / (len(positive) * len(negative))


def metrics(records, cohorts):
    groups = defaultdict(list)
    for record in records:
        groups[record["study"]].append(record)
    results, filters = [], []
    for name, cohort in [(MAIN, records)] + [(study, groups[study]) for study in cohorts]:
        for method in METHODS:
            scored = [row for row in cohort if row["scores"][method] is not None]
            labels = [r["truth"] for r in scored]
            raw = [r["scores"][method] for r in scored]
            counts = confusion(labels, [r["calls"][method] for r in scored])
            results.append(dict(cohort=name, method=method, panel_n=len(cohort), scored_n=len(scored),
                                missing_n=len(cohort) - len(scored), scored_positive=sum(labels),
                                scored_negative=len(scored) - sum(labels), **counts, auroc=auc(labels, raw)))
            if method not in METHODS[:2]:
                continue
            baseline = counts
            for rule in FILTERS:
                retained = [r["calls"][method] and (rule == "Baseline" or
                            (r["g1"] if rule == "G1" else r["g1g2"])) for r in scored]
                observed = confusion(labels, retained)
                assert observed["tp"] <= baseline["tp"] and observed["fp"] <= baseline["fp"]
                deltas = {field + "_delta_pp": (100 * (observed[field] - baseline[field])
                          if None not in (observed[field], baseline[field]) else None)
                          for field in ("fpr", "precision")}
                filters.append(dict(cohort=name, method=method, condition=rule, scored_n=len(scored),
                                    scored_positive=sum(labels), scored_negative=len(scored) - sum(labels),
                                    **{field: observed[field] for field in ("tp", "fp", "fpr", "precision")},
                                    tp_delta=observed["tp"]-baseline["tp"],
                                    fp_delta=observed["fp"]-baseline["fp"], **deltas))
    return results, filters


def write_tsv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def verify(path, observed):
    expected = read_tsv(path)
    if len(expected) != len(observed):
        raise ValueError(f"Row count mismatch in {path.name}.")
    for number, (reference, regenerated) in enumerate(zip(expected, observed, strict=True), start=2):
        if list(reference) != list(regenerated):
            raise ValueError(f"Columns do not match in {path.name}.")
        for key, value in regenerated.items():
            if isinstance(value, float):
                same = reference[key] != "" and math.isclose(value, float(reference[key]), rel_tol=0, abs_tol=1e-12)
            else:
                same = reference[key] == ("" if value is None else str(value))
            if not same:
                raise ValueError(f"{path.name}:{number} disagrees in column {key!r}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="A new directory for the recomputed TSVs.")
    args = parser.parse_args()
    records, cohorts = load_panel(ROOT)
    baseline, post_filters = metrics(records, cohorts)
    results = {"metrics.tsv": baseline, "filter_metrics.tsv": post_filters}
    for name, rows in results.items():
        verify(ROOT / "expected" / name, rows)
    args.out.mkdir(parents=True)
    for name, rows in results.items():
        write_tsv(args.out / name, rows)
    print(f"Verified {len(records)} peptides, {len(baseline)} metric rows and {len(post_filters)} filter rows.")


if __name__ == "__main__":
    main()
