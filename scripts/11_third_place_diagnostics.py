#!/usr/bin/env python3
"""Step 5B diagnostics using saved review vectors and Step 4 anchors."""
import argparse
import csv
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "third_place_scores", ROOT / "scripts" / "10_third_place_scores.py"
)
STEP4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(STEP4)
EMB = STEP4.EMB
METRICS = ("positive_similarity", "negative_similarity", "difference_score")
TOL = 1e-12
SAVED_FLOAT32_TOL = 5e-8


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(checks, name, actual, expected, tolerance=TOL):
    actual, expected = np.asarray(actual), np.asarray(expected)
    require(actual.shape == expected.shape, f"{name}: shape mismatch")
    error = float(np.max(np.abs(actual - expected)))
    require(error <= tolerance, f"{name}: max error {error} exceeds {tolerance}")
    checks[name] = {"max_abs_error": error, "tolerance": tolerance}


def load_groups(paths, summary, raw, counties):
    """Verify index provenance and assemble row-to-business and row-to-county maps."""
    businesses = EMB.load_keyed_jsonl(paths["businesses"], "businesses")
    crosswalk = EMB.load_keyed_jsonl(paths["crosswalk"], "crosswalk")
    require(businesses.keys() == crosswalk.keys(), "Business/crosswalk ID sets differ")
    records, _ = EMB.select_embeddable_reviews(paths["reviews"], businesses, crosswalk)
    config = summary["configuration"]
    records = EMB.stratified_sample(records, config["max_reviews"], config["sample_seed"])
    index = EMB.load_index(paths["review_index"])
    require(
        raw.shape == (len(index), summary["model"]["embedding_dimension"])
        and raw.dtype == np.float32
        and len(index) == len(records) == summary["counts"]["reviews_embedded_this_run"],
        "Embedding shape, dtype, index or eligible review counts disagree",
    )
    by_business = defaultdict(list)
    by_county = defaultdict(list)
    ids_by_county = defaultdict(set)
    for i, (entry, source) in enumerate(zip(index, records)):
        expected = {key: source[key] for key in EMB.INDEX_FIELDS if key != "row_index"}
        require(entry == dict(expected, row_index=i), f"Review index mismatch at row {i}")
        business, fips = entry["gmap_id"], entry["county_fips"]
        by_business[business].append(i)
        by_county[fips].append(i)
        ids_by_county[fips].add(business)
    totals, with_text, labels, _ = EMB.business_counts(businesses, crosswalk, ids_by_county)
    require(len(counties) == len(by_county) and {c["county_fips"] for c in counties} == by_county.keys(),
            "County FIPS sets disagree")
    require(EMB.county_labels(index) == {fips: labels[fips] for fips in by_county},
            "Indexed county names/state FIPS disagree with crosswalk labels")
    for row in counties:
        fips = row["county_fips"]
        require(
            (row["county_name"], row["state_fips"]) == labels[fips]
            and row["n_businesses_total"] == totals[fips]
            and row["n_businesses_with_text"] == with_text[fips]
            and row["n_reviews_embedded"] == len(by_county[fips]),
            f"County metadata or counts disagree for {fips}",
        )
    return index, by_business, by_county, ids_by_county


def score_columns(projections):
    positive, negative = projections.T
    return np.column_stack((positive, negative, positive - negative))


def project(rows, anchors):
    return np.column_stack([np.sum(rows * anchor, axis=1) for anchor in anchors])


def compute_scores(raw, by_business, by_county, anchors, checks):
    """Project unit reviews and accumulate vector sums in bounded-size batches."""
    business_ids = sorted(by_business)
    county_ids = list(by_county)
    business_rows = np.empty(len(raw), dtype=np.intp)
    county_rows = np.empty(len(raw), dtype=np.intp)
    for i, business in enumerate(business_ids):
        business_rows[by_business[business]] = i
    for i, fips in enumerate(county_ids):
        county_rows[by_county[fips]] = i
    business_sums = np.zeros((len(business_ids), raw.shape[1]))
    county_sums = np.zeros((len(county_ids), raw.shape[1]))
    review_scores = np.empty((len(raw), len(METRICS)))
    unit_error = 0.0
    for start in range(0, len(raw), 4096):
        block = slice(start, start + 4096)
        unit, _ = EMB.l2_normalize_rows(raw[block])
        unit_error = max(unit_error, float(np.max(np.abs(np.linalg.norm(unit, axis=1) - 1))))
        review_scores[block] = score_columns(project(unit, anchors))
        np.add.at(business_sums, business_rows[block], unit)
        np.add.at(county_sums, county_rows[block], unit)
    compare(checks, "review_unit_norm", unit_error, 0.0)
    business_counts = np.bincount(business_rows)
    county_counts = np.bincount(county_rows)
    return (
        review_scores,
        business_ids,
        business_sums / business_counts[:, None],
        dict(zip(county_ids, county_sums / county_counts[:, None])),
    )


def score_means(means, anchors):
    return score_columns(np.column_stack([STEP4.cosine_rows(means, anchor) for anchor in anchors]))


def describe(scores):
    """Summarize the empirical distribution of each score in one county."""
    stats = {}
    quantiles = np.quantile(scores, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
    for j, metric in enumerate(METRICS):
        values = scores[:, j]
        stats.update({f"{metric}_{q}": val for q, val in zip(
            ("p05", "p25", "median", "p75", "p95"), quantiles[:, j]
        )})
        stats[f"{metric}_mean"] = np.mean(values)
        stats[f"{metric}_std"] = np.std(values, ddof=0)
    diff = scores[:, 2]
    for label, predicate in (("positive", diff > 0), ("negative", diff < 0), ("zero", diff == 0)):
        stats[f"proportion_{label}_difference"] = np.mean(predicate)
    return stats


def variance_rows(groups, scope, level, checks):
    """Decompose empirical variance using county weights proportional to unit counts."""
    sizes = np.array([len(group) for group in groups])
    pooled = np.concatenate(groups)
    grand = np.mean(pooled, axis=0)
    total = np.var(pooled, axis=0)
    within = np.average([np.var(group, axis=0) for group in groups], axis=0, weights=sizes)
    between = np.average([(np.mean(group, axis=0) - grand) ** 2 for group in groups],
                         axis=0, weights=sizes)
    compare(checks, f"variance_identity_{scope}_{level}", total, within + between)
    return [
        dict(scope=scope, level=level, metric=metric, n_counties=len(groups), n_units=len(pooled),
             mean=grand[j], std=np.sqrt(total[j]), variance=total[j],
             within_county_variance=within[j], between_county_variance=between[j],
             between_share=between[j] / total[j] if total[j] else "")
        for j, metric in enumerate(METRICS)
    ]


def validate_ranges(scores, anchors):
    # The difference is a projection onto the difference of the two unit anchors.
    bounds = np.array([1, 1, np.linalg.norm(anchors[0] - anchors[1])])
    require(np.isfinite(scores).all() and np.all(np.abs(scores) <= bounds + TOL),
            "Non-finite or out-of-range score")


def analyze(raw, index, counties, groups, anchors, baseline, checks):
    """Score businesses, rebuild county estimators, and compare distributions."""
    by_business, by_county, ids_by_county = groups
    review, ids, means, review_weighted = compute_scores(raw, by_business, by_county, anchors, checks)
    business = score_means(means, anchors)
    mean_review = np.stack([np.mean(review[by_business[b]], axis=0) for b in ids])
    norms = np.linalg.norm(means, axis=1)
    compare(checks, "business_cosine_times_norm_equals_mean_review",
            business * norms[:, None], mean_review)
    require(np.all(norms <= 1 + TOL), "Business mean norms exceed one")
    for j, anchor in enumerate(anchors):
        positions = np.linspace(0, len(raw) - 1, min(32, len(raw)), dtype=int)
        reference = [STEP4.cosine_python(raw[i], anchor) for i in positions]
        compare(checks, f"review_cosine_independent_anchor_{j}", review[positions, j], reference)

    business_position = {b: i for i, b in enumerate(ids)}
    business_counts = np.array([len(by_business[b]) for b in ids])
    county_rows, review_summary, business_summary = [], [], []
    grouped_scores = defaultdict(list)
    require(baseline.keys() == by_county.keys(), "Step 4 CSV and diagnostic county sets differ")
    for row in counties:
        fips = row["county_fips"]
        ix = by_county[fips]
        bx = [business_position[b] for b in sorted(ids_by_county[fips])]
        sizes = business_counts[bx]
        require(sizes.sum() == len(ix), f"Business review counts disagree for {fips}")
        review_mean = review_weighted[fips]
        business_mean = np.mean(means[bx], axis=0)
        compare(checks, f"review_weighting_identity_{fips}",
                np.average(means[bx], weights=sizes, axis=0), review_mean)
        compare(checks, f"saved_county_embedding_{fips}", review_mean,
                row["embedding"], SAVED_FLOAT32_TOL)
        saved, rebuilt, equal = score_means(np.stack(
            [row["embedding"], review_mean, business_mean]
        ), anchors)
        previous = baseline[fips]
        csv_scores = np.array([float(previous[metric]) for metric in METRICS])
        compare(checks, f"step4_csv_from_saved_embedding_{fips}", saved, csv_scores)
        compare(checks, f"step4_csv_from_review_embeddings_{fips}",
                rebuilt, csv_scores, SAVED_FLOAT32_TOL)
        review_norm, business_norm = np.linalg.norm([review_mean, business_mean], axis=1)
        compare(checks, f"review_weighted_projection_{fips}",
                rebuilt * review_norm, np.mean(review[ix], axis=0))
        compare(checks, f"business_equal_projection_{fips}",
                equal * business_norm, np.mean(mean_review[bx], axis=0))
        meta = {key: value for key, value in row.items() if key != "embedding"}
        for key in ("county_name", "state_fips", "n_businesses_total",
                    "n_businesses_with_text", "n_reviews_embedded"):
            require(str(meta[key]) == previous[key], f"Step 4 CSV count or metadata mismatch for {fips}: {key}")
        meta["low_sample"] = STEP4.is_low_sample(meta["n_businesses_total"], len(ix))
        require(str(meta["low_sample"]).lower() == previous["low_sample"],
                f"Step 4 low-sample flag mismatch for {fips}")
        comparison = dict(meta, business_equal_l2_norm=business_norm)
        for prefix, values in (("review_weighted", csv_scores), ("business_equal", equal),
                               ("business_equal_minus_review_weighted", equal - csv_scores)):
            comparison.update({f"{prefix}_{k}": v for k, v in zip(METRICS, values)})
        county_rows.append(comparison)
        review_summary.append(dict(meta, **describe(review[ix])))
        business_summary.append(dict(meta, **describe(business[bx])))
        grouped_scores[fips] = [review[ix], business[bx], mean_review[bx], csv_scores, equal]
        for scores in (saved, rebuilt, equal):
            validate_ranges(scores, anchors)

    for scores in (review, business, mean_review):
        validate_ranges(scores, anchors)
    checks["finite_and_bounded_scores"] = True
    business_rows = []
    for i, b in enumerate(ids):
        first = index[by_business[b][0]]
        item = {key: first[key] for key in ("gmap_id", "county_fips", "county_name", "state_fips")}
        item.update(n_reviews=int(business_counts[i]), mean_embedding_l2_norm=norms[i])
        item.update(zip(METRICS, business[i]))
        item.update({f"mean_review_{k}": v for k, v in zip(METRICS, mean_review[i])})
        business_rows.append(item)

    variance = []
    for scope in ("all_counties", "exclude_low_sample"):
        chosen = [grouped_scores[row["county_fips"]] for row in county_rows
                  if scope == "all_counties" or not row["low_sample"]]
        if not chosen:
            continue
        levels = ("review", "business_cosine_of_mean", "business_mean_review_cosine",
                  "county_review_weighted", "county_business_equal")
        for i, level in enumerate(levels):
            # Each county-level group has one score and therefore zero within-county variance.
            variance.extend(variance_rows([np.atleast_2d(group[i]) for group in chosen],
                                          scope, level, checks))
    return county_rows, review_summary, business_summary, business_rows, variance, grouped_scores


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_diagnostics(figures, state, county_rows, grouped_scores):
    """Plot distribution intervals and paired county scores on their respective scales."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [
        f'{row["county_name"]} ({row["state_fips"]})' + (" *" if row["low_sample"] else "")
        for row in county_rows
    ]
    grouped = [grouped_scores[row["county_fips"]] for row in county_rows]
    positions = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), sharey=True, sharex=True, layout="constrained")
    for j, (axis, title, color) in enumerate(zip(
        axes, ("Reviews", "Businesses"), ("#176b92", "#a64b23")
    )):
        quantiles = np.array([np.quantile(group[j][:, 2], [.05, .25, .5, .75, .95])
                              for group in grouped])
        axis.axvline(0, color="0.65", linestyle="--", linewidth=1)
        axis.hlines(positions, quantiles[:, 0], quantiles[:, 4], color=color, linewidth=1.5)
        axis.hlines(positions, quantiles[:, 1], quantiles[:, 3], color=color, linewidth=6)
        axis.scatter(quantiles[:, 2], positions, color="white", edgecolor=color, zorder=3)
        axis.set(title=title, xlabel="Positive minus negative cosine")
    axes[0].set_yticks(positions, labels)
    axes[0].invert_yaxis()
    fig.suptitle("County score distributions\nMedian, middle 50%, and 5th–95th percentiles · * Low sample")
    fig.savefig(figures / f"third_place_distributions_{state}.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    baseline = [group[3][2] for group in grouped]
    equal = [group[4][2] for group in grouped]
    axis.axvline(0, color="0.65", linestyle="--", linewidth=1)
    axis.hlines(positions, baseline, equal, color="0.6", linewidth=1.5)
    axis.scatter(baseline, positions, marker="o", facecolors="white", edgecolors="#176b92",
                 zorder=3, label="Review-weighted baseline")
    axis.scatter(equal, positions, marker="x", color="#a64b23", zorder=4, label="Business-equal")
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.set(title="County scores by weighting strategy · * Low sample",
             xlabel="Positive minus negative cosine")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    fig.savefig(figures / f"third_place_county_weighting_{state}.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", default="New_York")
    args = parser.parse_args()
    state = args.state
    paths = dict(STEP4.input_paths(state), **EMB.input_paths(state), **STEP4.output_paths(state))
    hashes = {key: STEP4.sha256_file(path) for key, path in paths.items()}
    summary = json.loads(paths["embedding_summary"].read_text(encoding="utf-8"))
    prior = json.loads(paths["scores_json"].read_text(encoding="utf-8"))
    for key, item in (summary["inputs"] | prior["inputs"]).items():
        require(hashes[key] == item["sha256"], f"{key} differs from its historical hash")
    with np.load(paths["anchors"], allow_pickle=False) as archive:
        model = summary["model"]
        require(str(archive["model_name"]) == model["name"]
                and str(archive["revision"]) == model["revision"], "Anchor model mismatch")
        require(str(archive["positive_text"]) == STEP4.POSITIVE_TEXT
                and str(archive["negative_text"]) == STEP4.NEGATIVE_TEXT, "Anchor text mismatch")
        anchors, _ = EMB.l2_normalize_rows(np.stack(
            [archive["positive_embedding"], archive["negative_embedding"]]
        ))
    counties, aggregation, _ = STEP4.load_county_matrix(paths["county_embeddings"])
    require(aggregation == EMB.AGGREGATION, "Unexpected county embedding aggregation")
    with paths["scores_csv"].open(encoding="utf-8", newline="") as handle:
        baseline_rows = list(csv.DictReader(handle))
    baseline = {row["county_fips"]: row for row in baseline_rows}
    require(len(baseline) == len(baseline_rows), "Step 4 CSV contains duplicate FIPS")
    raw = np.load(paths["review_embeddings"], mmap_mode="r", allow_pickle=False)
    index, *groups = load_groups(paths, summary, raw, counties)
    checks = {"historical_input_hashes_match": True, "index_source_crosswalk_and_counts_match": True}
    compare(checks, "anchor_unit_norm", np.linalg.norm(anchors, axis=1), np.ones(2))
    compare(checks, "anchor_cosine_matches_step4",
            anchors[0] @ anchors[1], prior["diagnostics"]["anchor_to_anchor_cosine"])
    *tables, grouped_scores = analyze(raw, index, counties, groups, anchors, baseline, checks)
    after = {key: STEP4.sha256_file(path) for key, path in paths.items()}
    require(hashes == after, "An input changed during diagnostics")
    checks["input_hashes_unchanged"] = True

    results = ROOT / "results"
    tables_dir, figures = results / "tables", results / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    for name, rows in zip(("county_weighting", "review_summary", "business_summary",
                           "business_scores", "variance"), tables):
        write_csv(tables_dir / f"third_place_{name}_{state}.csv", rows)
    plot_diagnostics(figures, state, tables[0], grouped_scores)
    report = {
        "state": state,
        "n_reviews": len(index),
        "n_businesses": len(tables[3]),
        "n_counties": len(counties),
        "low_sample_counties": [row["county_fips"] for row in tables[0] if row["low_sample"]],
        "low_sample_rule": "Step 4: fewer than 30 mapped businesses or 100 embedded reviews",
        "std_ddof": 0,
        "quantile_method": "linear interpolation",
        "variance_method": (
            "Population variance of observed scores. Within is the unit-count-weighted mean "
            "of county variances. Between is the variance of county means with the same weights. "
            "Each review or embedded business is one unit at its respective level. County "
            "estimators contribute one score per county, so their within component is zero."
        ),
        "inputs": {key: {"path": STEP4.rel(path), "sha256_before": hashes[key],
                         "sha256_after": after[key]} for key, path in paths.items()},
        "validation": {"passed": True, "checks": checks},
    }
    STEP4.write_json(tables_dir / f"third_place_diagnostics_{state}.json", report)
    print(f"Step 5B validated {len(index):,} reviews, {len(tables[3]):,} businesses, "
          f"and {len(counties)} counties for {state}.")


if __name__ == "__main__":
    main()
