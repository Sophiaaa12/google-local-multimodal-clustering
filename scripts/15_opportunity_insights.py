#!/usr/bin/env python3
"""Step 9. Descriptive county FIPS joins to Opportunity Atlas Table 5."""
import argparse
import csv
import io
import re
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

import numpy as np

A = __import__("12_anchor_validation")
D, S, ROOT = A.D, A.S, A.ROOT
SOURCE = "https://www2.census.gov/ces/opportunity/county_outcomes.zip"
CODEBOOK = "https://www2.census.gov/ces/opportunity/Codebook-for-Table-5.pdf"
OUTCOMES = {
    "kfr_pooled_pooled_p25": ("Adult household income rank", "Household income rank, 2014–15"),
    "coll_pooled_pooled_p25": ("Four-year college completion", "Four-year college degree fraction"),
}
ESTIMATORS = ("review_weighted", "business_equal")


def atlas_rows(path):
    """Read the public ZIP without writing a decompressed copy."""
    result = {}
    with ZipFile(path) as archive, archive.open("county_outcomes.csv") as raw:
        rows = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", newline=""))
        D.require({"state", "county", *OUTCOMES}.issubset(rows.fieldnames), "Unexpected Atlas schema")
        for row in rows:
            state, county = row["state"].strip(), row["county"].strip()
            D.require(bool(re.fullmatch(r"[0-9]{1,2}", state) and re.fullmatch(r"[0-9]{1,3}", county)),
                      f"Malformed Atlas FIPS: {state}/{county}")
            fips = state.zfill(2) + county.zfill(3)
            D.require(fips not in result, f"Duplicate Atlas FIPS: {fips}")
            vals = {name: float(row[name]) if row[name].strip() not in ("", ".") else None
                    for name in OUTCOMES}
            D.require(all(value is None or np.isfinite(value) for value in vals.values()), "Nonfinite Atlas data")
            result[fips] = vals
    return result


def join(county_path, atlas):
    """Left join all scored counties and retain explicit outcome missingness."""
    output, seen = [], set()
    with county_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            fips = row["county_fips"]
            D.require(bool(re.fullmatch(r"[0-9]{5}", fips)) and fips[:2] == row["state_fips"]
                      and fips not in seen, f"Invalid or duplicate score FIPS: {fips}")
            seen.add(fips)
            flag = row["low_sample"].lower()
            D.require(flag in ("true", "false"), f"Invalid low-sample flag: {fips}")
            scores = {name: float(row[f"{name}_difference_score"]) for name in ESTIMATORS}
            D.require(all(np.isfinite(score) and abs(score) <= 2 for score in scores.values()),
                      f"Invalid score for {fips}")
            values = atlas.get(fips, dict.fromkeys(OUTCOMES))
            output.append(dict(county_fips=fips, county_name=row["county_name"],
                               low_sample=flag == "true", n_reviews=int(row["n_reviews_embedded"]),
                               n_text_businesses=int(row["n_businesses_with_text"]),
                               atlas_matched=fips in atlas, **scores, **values))
    return output


def review_dates(path, eligible_lines=None):
    """Audit the recorded review timestamps separately from the Atlas cohort dates."""
    timestamps = []
    missing = 0
    for line, row in A.E.iter_jsonl(path):
        if eligible_lines is not None and line not in eligible_lines:
            continue
        value = row.get("time")
        if isinstance(value, int) and 0 < value < 4_102_444_800_000:
            timestamps.append(value)
        else:
            missing += 1
    result = {"timestamped_reviews": len(timestamps), "missing_or_invalid": missing}
    if timestamps:
        for label, value in zip(("min", "p01", "median", "p99", "max"),
                                np.quantile(timestamps, [0, .01, .5, .99, 1])):
            result[label] = datetime.fromtimestamp(value / 1000, timezone.utc).date().isoformat()
    return result


def summarize(rows):
    results = []
    for scope in ("all", "exclude_low_sample"):
        selected = [row for row in rows if scope == "all" or not row["low_sample"]]
        for variable in OUTCOMES:
            complete = [row for row in selected if row[variable] is not None]
            y = np.array([row[variable] for row in complete])
            for estimator in ESTIMATORS:
                x = np.array([row[estimator] for row in complete])
                p, r = A.correlations(x, y) if len(complete) >= 3 else (None, None)
                desc = {}
                for values, name in ((x, "score"), (y, "outcome")):
                    for label, fn in (("mean", np.mean), ("std", np.std), ("min", np.min), ("max", np.max)):
                        desc[f"{name}_{label}"] = float(fn(values)) if len(complete) else None
                results.append(dict(scope=scope, outcome=variable, estimator=estimator,
                                    n_scored=len(selected), n_complete=len(complete),
                                    n_unmatched=sum(not row["atlas_matched"] for row in selected),
                                    n_missing_in_matched=sum(row["atlas_matched"] and row[variable] is None
                                                             for row in selected),
                                    pearson=p, spearman=r, **desc))
    return results


def plot(rows, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey="row", layout="constrained")
    for i, (variable, (_, ylabel)) in enumerate(OUTCOMES.items()):
        for j, estimator in enumerate(ESTIMATORS):
            ax = axes[i, j]
            for flag, color, name in ((False, "#126987", "Other counties"), (True, "#a04a23", "Low sample")):
                points = [row for row in rows if row[variable] is not None and row["low_sample"] == flag]
                if not points:
                    continue
                ax.scatter([row[estimator] for row in points], [row[variable] for row in points],
                           label=name, color=color, alpha=.75)
            if i == 0:
                ax.set_title(estimator.replace("_", " ").capitalize())
            if i == 1:
                ax.set_xlabel("Third-place cosine difference")
            if j == 0:
                ax.set_ylabel(ylabel)
    if any(row["low_sample"] for row in rows):
        axes[0, 1].legend(frameon=False, fontsize=8)
    fig.suptitle(title)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", type=Path, default=ROOT / "data/raw/opportunity_atlas_county_outcomes.zip")
    parser.add_argument("--expansion", type=Path,
                        default=ROOT / "data/processed/expansion_New_York_36_42_45x4/county_scores.csv")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--expansion-reviews", type=Path,
                        help="Review JSONL for the selected expansion. Defaults to reviews.jsonl next to scores.")
    args = parser.parse_args()
    output = ROOT / "results" / "tables" / "opportunity_insights"
    figures = ROOT / "results" / "figures"
    output.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    runs = {"baseline": ROOT / "results/tables/third_place_county_weighting_New_York.csv"}
    if not args.baseline_only:
        runs["expansion"] = args.expansion
    for path in runs.values():
        D.require(path.is_file(), f"Run score file is missing: {path}")
    atlas = atlas_rows(args.atlas)
    baseline_paths = S.input_paths("New_York")
    baseline_dates = review_dates(
        A.E.input_paths("New_York")["reviews"],
        {row["source_line"] for row in A.E.load_index(baseline_paths["review_index"])},
    )
    dates = {"baseline": baseline_dates}
    if not args.baseline_only:
        date_source = args.expansion_reviews or args.expansion.with_name("reviews.jsonl")
        dates["expansion"] = review_dates(date_source) if date_source.is_file() else None
    manifest = {}
    for label, path in runs.items():
        rows = join(path, atlas)
        D.write_csv(output / f"{label}_joined.csv", rows)
        D.write_csv(output / f"{label}_summary.csv", summarize(rows))
        plot(rows, figures / f"opportunity_insights_{label}.png",
             f"Opportunity Atlas and third-place scores · {label.capitalize()}")
        manifest[label] = dict(input=S.rel(path), score_sha256=S.sha256_file(path),
                               recorded_review_dates_utc=dates[label],
                               n_scored=len(rows), n_matched=sum(row["atlas_matched"] for row in rows),
                               unmatched_fips=[row["county_fips"] for row in rows if not row["atlas_matched"]],
                               n_missing={key: sum(row[key] is None for row in rows) for key in OUTCOMES})
    S.write_json(output / ("baseline_manifest.json" if args.baseline_only else "manifest.json"),
                 dict(source=SOURCE, codebook=CODEBOOK, atlas_sha256=S.sha256_file(args.atlas),
                      atlas_rows=len(atlas), atlas_geography="2010 county FIPS",
                      score_geography="2026 TIGER county FIPS, joined by identical codes",
                      cohort="1978–1983 births, race and gender pooled, parental national income p25",
                      outcomes=OUTCOMES, runs=manifest, dependencies={name: A.E.package_version(name)
                                  for name in ("numpy", "matplotlib")}))
    print(manifest)


if __name__ == "__main__":
    main()
