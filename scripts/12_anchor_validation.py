#!/usr/bin/env python3
"""Step 6. Baseline score strata, blank annotation worksheet and anchor sensitivity."""
import argparse
import csv
import hashlib
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_script(filename):
    spec = importlib.util.spec_from_file_location(Path(filename).stem, ROOT / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


D = load_script("11_third_place_diagnostics.py")
S = D.STEP4
E = D.EMB
ALTERNATIVES = {
    "baseline_paraphrase": (
        "A welcoming local meeting place where neighbors, friends, and regular visitors stay to talk and connect.",
        "An impersonal stop where customers finish their business quickly and leave without socializing or feeling connected.",
    ),
    "social_behavior": (
        "People stay to chat, meet friends, and spend time together at this local gathering spot.",
        "People complete their purchases and leave quickly, with little conversation or time spent together.",
    ),
    "belonging": (
        "Neighbors return regularly, recognize one another, and feel welcome in this shared place.",
        "Visitors are treated anonymously and have little chance to form connections with other people there.",
    ),
}


def correlations(x, y):
    def ranks(values):
        _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
        return (np.cumsum(counts) - (counts - 1) / 2)[inverse]

    def pearson(a, b):
        return float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 and np.ptp(a) and np.ptp(b) else None

    return pearson(x, y), pearson(ranks(x), ranks(y))


def worksheet(state, output, index, scores, seed):
    """Sample one review per county/stratum/category round, with no repeated business per cell."""
    paths = E.input_paths(state)
    businesses = E.load_keyed_jsonl(paths["businesses"], "businesses")
    from collections import defaultdict
    cells = defaultdict(list)
    for i, row in enumerate(index):
        cells[row["county_fips"]].append(i)
    selected = []
    for fips, rows in sorted(cells.items()):
        values = scores[rows]
        low, high = np.quantile(values, [.1, .9])
        for band, mask in (
            ("negative_tail", (values <= low) & (values < 0)),
            ("near_zero", np.abs(values) <= np.quantile(np.abs(values), .1)),
            ("positive_tail", (values >= high) & (values > 0)),
        ):
            pool = np.asarray(rows)[mask]
            rng = np.random.default_rng(int.from_bytes(
                hashlib.sha256(f"{seed}:{fips}:{band}".encode()).digest()[:8], "big"))
            seen_categories, seen_businesses = set(), set()
            for i in rng.permutation(pool):
                gmap = index[i]["gmap_id"]
                categories = businesses[gmap].get("category") or []
                category = categories[0] if categories else "(unknown)"
                if category in seen_categories or gmap in seen_businesses:
                    continue
                selected.append((i, band, category))
                seen_categories.add(category)
                seen_businesses.add(gmap)
                if len(seen_categories) == 3:
                    break
    order = np.random.default_rng(seed).permutation(len(selected))
    lines = {index[i]["source_line"] for i, _, _ in selected}
    texts = {line: row["text"].strip() for line, row in E.iter_jsonl(paths["reviews"]) if line in lines}
    sheet, key = [], []
    for j, position in enumerate(order):
        i, band, category = selected[position]
        row = index[i]
        item_id = f"R{j + 1:03}"
        sheet.append(dict(item_id=item_id, review_text=texts[row["source_line"]], interaction="",
                          belonging="", gathering="", lingering="", transactional="", evidence="", notes=""))
        key.append(dict(item_id=item_id, **row, category=category, stratum=band, difference_score=scores[i]))
    for path, rows in ((output / "annotation_worksheet.csv", sheet), (output / "annotation_key.csv", key)):
        if path.exists():
            if path.name == "annotation_worksheet.csv":
                with path.open(encoding="utf-8", newline="") as handle:
                    previous = list(csv.DictReader(handle))
                if previous != rows:
                    raise ValueError(f"Existing worksheet differs or contains annotations: {path}")
        D.write_csv(path, rows)
    return len(sheet)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", default="New_York")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--worksheet-only", action="store_true")
    args = parser.parse_args()
    output = ROOT / "results" / "tables" / f"anchor_validation_{args.state}"
    output.mkdir(parents=True, exist_ok=True)
    paths = S.input_paths(args.state)
    raw = np.load(paths["review_embeddings"], mmap_mode="r")
    index = E.load_index(paths["review_index"])
    counties, _, means = S.load_county_matrix(paths["county_embeddings"])
    if len(index) != len(raw) or any(row["row_index"] != i for i, row in enumerate(index)):
        raise ValueError("Review index alignment failed")
    with np.load(S.output_paths(args.state)["anchors"]) as archive:
        original = np.stack([archive[f"{p}_embedding"] for p in ("positive", "negative")])
    anchor_pairs = {"baseline": original}
    base = np.concatenate([
        D.score_means(raw[i:i + 4096], original)[:, 2] for i in range(0, len(raw), 4096)
    ])
    n_sample = worksheet(args.state, output, index, base, args.seed)
    print(f"Prepared {n_sample} annotation rows")
    if args.worksheet_only:
        return
    model, _, _ = S.load_pinned_model("cpu", S.EXPECTED_REVISION)
    for name, pair in ALTERNATIVES.items():
        anchor_pairs[name] = E.encode_reviews(model, list(pair), 2, "cpu")
    control = E.encode_reviews(model, [S.POSITIVE_TEXT, S.NEGATIVE_TEXT], 2, "cpu")
    D.compare({}, "re-encoded baseline anchors", control, original, 1e-5)
    units, _ = E.l2_normalize_rows(np.concatenate(list(anchor_pairs.values())))
    fips = np.array([row["county_fips"] for row in index])
    county_scores = {name: D.score_means(means, pair) for name, pair in anchor_pairs.items()}
    tables, stability, county_table = [], [], []
    for j, name in enumerate(anchor_pairs):
        pair = units[2*j:2*j+2]
        rs = np.concatenate([D.score_means(raw[i:i+4096], pair) for i in range(0, len(raw), 4096)])
        D.validate_ranges(rs, pair)
        cs = county_scores[name]
        for k, row in enumerate(counties):
            county = row["county_fips"]
            county_table.append(dict(formulation=name, county_fips=county,
                                     county_name=row["county_name"], **dict(zip(D.METRICS, cs[k]))))
            tables.append(dict(formulation=name, county_fips=county, **D.describe(rs[fips == county])))
        keep = [i for i, row in enumerate(counties)
                if not S.is_low_sample(row["n_businesses_total"], row["n_reviews_embedded"])]
        for scope, x, y in (
            ("review", base, rs[:, 2]),
            ("county", county_scores["baseline"][:, 2], cs[:, 2]),
            ("county_exclude_low_sample", county_scores["baseline"][keep, 2], cs[keep, 2]),
        ):
            p, s = correlations(x, y)
            stability.append(dict(formulation=name, scope=scope, n=len(x), pearson=p, spearman=s,
                                  sign_agreement=np.mean(np.sign(x) == np.sign(y))))
    D.write_csv(output / "review_distributions.csv", tables)
    D.write_csv(output / "county_scores.csv", county_table)
    D.write_csv(output / "stability.csv", stability)
    np.savez(output / "anchors.npz", **anchor_pairs)
    S.write_json(output / "manifest.json", dict(state=args.state, seed=args.seed, n_sample=n_sample,
                 n_reviews=len(raw), model=E.MODEL_NAME, revision=S.EXPECTED_REVISION,
                 alternatives=ALTERNATIVES, human_validation="pending",
                 dependencies={name: E.package_version(name) for name in ("numpy", "torch", "sentence-transformers")}))
    print(f"Scored {len(raw)} reviews across {len(anchor_pairs)} anchor formulations")


if __name__ == "__main__":
    main()
