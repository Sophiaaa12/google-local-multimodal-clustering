#!/usr/bin/env python3
"""Step 8. State-stratified MiniLM pilot using local Google Local and TIGER files."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

A = __import__("12_anchor_validation")
D, S, E, ROOT = A.D, A.S, A.E, A.ROOT
PRE = A.load_script("03_preprocess.py")
GEO = A.load_script("09_county_crosswalk.py")


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def map_metadata(meta, shp, state_fips):
    """Build the statewide mapped business population before sampling."""
    from pyproj import Transformer, CRS
    import shapefile

    with shapefile.Reader(str(shp)) as reader:
        boxes = [reader.shape(i).bbox for i, record in enumerate(reader.iterRecords())
                 if record["STATEFP"] == state_fips]
    D.require(bool(boxes), f"No TIGER counties for state FIPS {state_fips}")
    bounds = (min(b[0] for b in boxes), min(b[1] for b in boxes),
              max(b[2] for b in boxes), max(b[3] for b in boxes))
    candidates, _ = GEO.load_candidate_counties(shp, bounds)
    crs, _, _, _ = GEO.load_crs(shp.with_suffix(".prj"))
    transformer = Transformer.from_crs(CRS.from_epsg(4326), crs, always_xy=True)
    tally = Counter()
    businesses = {}
    for line in PRE._scan(meta):
        row = json.loads(line)
        business = row.get("gmap_id")
        lat, lon = row.get("latitude"), row.get("longitude")
        tally["metadata_rows"] += 1
        if not isinstance(business, str) or not business or not GEO.valid_coordinate(lat, lon):
            tally["invalid_id_or_coordinate_rows"] += 1
            continue
        if business in businesses:
            tally["duplicate_valid_business_rows"] += 1
        businesses[business] = {field: row.get(field) for field in PRE.BUSINESS_FIELDS}
    in_bounds = [row for row in businesses.values()
                 if bounds[0] <= row["longitude"] <= bounds[2] and bounds[1] <= row["latitude"] <= bounds[3]]
    tally["unique_valid_coordinate_businesses"] = len(businesses)
    tally["outside_state_bbox"] = len(businesses) - len(in_bounds)
    assigned, _ = GEO.assign(in_bounds, transformer, candidates)
    by_county = defaultdict(list)
    for row in assigned:
        tally[row["match_status"]] += 1
        if row["match_status"] == "matched" and row["state_fips"] == state_fips:
            by_county[row["county_fips"]].append(row)
    tally["matched_target_state"] = sum(map(len, by_county.values()))
    return businesses, by_county, candidates, tally


def extract(args, out, meta, raw_reviews):
    businesses, by_county, candidates, tally = map_metadata(meta, args.tiger, args.state_fips)
    sampled_geo, reservoirs = {}, {}
    for fips, rows in sorted(by_county.items()):
        def priority(row):
            return hashlib.sha256(f"{args.seed}:{fips}:{row['gmap_id']}".encode()).digest()

        for row in sorted(rows, key=priority)[:args.businesses_per_county]:
            key = row["gmap_id"]
            sampled_geo[key] = row
            reservoirs[key] = PRE.ReviewReservoir(args.reviews_per_business, PRE._review_rng(args.seed, key))
    D.require(bool(reservoirs), "No businesses sampled")
    print(f"Mapped {tally['matched_target_state']:,} unique businesses; extracting reviews for "
          f"{len(reservoirs):,} businesses across {len(by_county)} counties", flush=True)
    digest = S.sha256_file(raw_reviews)
    for i, line in enumerate(PRE._scan(raw_reviews), 1):
        record = json.loads(line)
        reservoir = reservoirs.get(record.get("gmap_id"))
        if reservoir is None:
            continue
        tally["raw_reviews_for_sample"] += 1
        text = E.prepare_review_text(record.get("text"))
        if text is None:
            continue
        tally["usable_raw_reviews_for_sample"] += 1
        reservoir.add(i, {**{field: record.get(field) for field in ("gmap_id", "rating", "time")},
                          "raw_source_line": i, "text": text})
    write_jsonl(out / "businesses.jsonl", [businesses[key] for key in sampled_geo])
    write_jsonl(out / "crosswalk.jsonl", sampled_geo.values())
    write_jsonl(out / "reviews.jsonl", (review for r in reservoirs.values() for review in r.chosen()))
    coverage = []
    for item in sorted(candidates, key=lambda row: row["county_fips"]):
        if item["state_fips"] != args.state_fips:
            continue
        fips = item["county_fips"]
        selected = [r for key, r in reservoirs.items() if sampled_geo[key]["county_fips"] == fips]
        n_reviews = sum(len(r.items) for r in selected)
        n_businesses_with_text = sum(bool(r.items) for r in selected)
        coverage.append(dict(county_fips=fips, county_name=item["county_name"], state_fips=args.state_fips,
                             population_businesses=len(by_county[fips]), n_businesses_total=len(selected),
                             n_businesses_with_text=n_businesses_with_text,
                             n_reviews_embedded=n_reviews,
                             usable_raw_reviews_for_sample=sum(r.seen for r in selected),
                             low_sample=n_businesses_with_text < 30 or n_reviews < 100))
    D.write_csv(out / "coverage.csv", coverage)
    tiger_files = [args.tiger.with_suffix(suffix) for suffix in (".shp", ".shx", ".dbf", ".prj", ".cpg")]
    sources = {S.rel(p): S.sha256_file(p) for p in [meta, *tiger_files] if p.is_file()}
    sources[S.rel(raw_reviews)] = digest
    S.write_json(out / "extraction.json", dict(state=args.state, state_fips=args.state_fips, seed=args.seed,
                 businesses_per_county=args.businesses_per_county, reviews_per_business=args.reviews_per_business,
                 counts=dict(tally), source_hashes=sources,
                 extracted_hashes={name: S.sha256_file(out / name) for name in
                                   ("businesses.jsonl", "crosswalk.jsonl", "reviews.jsonl", "coverage.csv")}))
    print("Expansion extraction complete", flush=True)


def embed(args, out):
    import csv
    import torch

    info = json.loads((out / "extraction.json").read_text())
    for name, expected in info["extracted_hashes"].items():
        D.require(S.sha256_file(out / name) == expected, f"Extraction hash mismatch for {name}")
    for key in ("state", "state_fips", "seed", "businesses_per_county", "reviews_per_business"):
        D.require(info[key] == getattr(args, key), f"Extraction configuration mismatch for {key}")
    businesses = E.load_keyed_jsonl(out / "businesses.jsonl", "expanded businesses")
    crosswalk = E.load_keyed_jsonl(out / "crosswalk.jsonl", "expanded crosswalk")
    records, counts = E.select_embeddable_reviews(out / "reviews.jsonl", businesses, crosswalk)
    D.require(len(records) == counts["reviews_read"] > 0, "Expansion review join failed")
    text = [rec["text"] for rec in records]
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    model, _, snapshot = S.load_pinned_model("cpu", S.EXPECTED_REVISION)
    D.require(S.revision_matches(S.revision_evidence(model, snapshot), S.EXPECTED_REVISION), "MiniLM revision mismatch")
    raw = E.encode_reviews(model, text, args.batch_size, "cpu")
    truncated = E.count_truncated(model, text)
    units, _ = E.l2_normalize_rows(raw)
    D.compare({}, "expanded unit reviews", np.linalg.norm(units, axis=1), np.ones(len(raw)))
    by_county = defaultdict(list)
    by_business = defaultdict(list)
    for i, rec in enumerate(records):
        by_county[rec["county_fips"]].append(i)
        by_business[rec["gmap_id"]].append(i)
    county_rows, review_weighted, business_equal = [], [], []
    with (out / "coverage.csv").open() as handle:
        coverage = list(csv.DictReader(handle))
    with np.load(S.output_paths(args.state)["anchors"]) as archive:
        D.require(str(archive["revision"]) == S.EXPECTED_REVISION, "Anchor revision mismatch")
        anchors = np.stack([archive[f"{p}_embedding"] for p in ("positive", "negative")])
    unit_anchors, _ = E.l2_normalize_rows(anchors)
    for row in coverage:
        fips = row["county_fips"]
        ix = by_county[fips]
        D.require(len(ix) == int(row["n_reviews_embedded"]), f"Coverage review count mismatch for {fips}")
        if not ix:
            continue
        ids = sorted({records[i]["gmap_id"] for i in ix})
        sizes = [len(by_business[b]) for b in ids]
        D.require(len(ids) == int(row["n_businesses_with_text"]) and max(sizes) <= args.reviews_per_business,
                  f"Coverage business count mismatch for {fips}")
        means = [np.mean(units[by_business[b]], axis=0) for b in ids]
        baseline, equal = np.mean(units[ix], axis=0), np.mean(means, axis=0)
        D.compare({}, "expanded review weighting identity", np.average(means, axis=0, weights=sizes), baseline)
        review_weighted.append(baseline)
        business_equal.append(equal)
        values = D.score_means(np.stack([baseline, equal]), anchors)
        D.validate_ranges(values, unit_anchors)
        county_rows.append(dict(row, **{f"{prefix}_{metric}": val
                                       for prefix, scores in zip(("review_weighted", "business_equal"), values)
                                       for metric, val in zip(D.METRICS, scores)}))
    D.write_csv(out / "county_scores.csv", county_rows)
    np.save(out / "review_embeddings.npy", raw)
    E.write_index(out / "review_index.jsonl", records)
    np.savez(out / "county_embeddings.npz", county_fips=[r["county_fips"] for r in county_rows],
             review_weighted=review_weighted, business_equal=business_equal)
    S.write_json(out / "embedding_manifest.json", dict(model=E.MODEL_NAME, revision=S.EXPECTED_REVISION,
                 anchor_sha256=S.sha256_file(S.output_paths(args.state)["anchors"]),
                 n_reviews=len(raw), n_businesses=len(by_business), n_counties=len(county_rows),
                 n_low_sample=sum(r["low_sample"].lower() == "true" for r in county_rows),
                 n_truncated=truncated, batch_size=args.batch_size,
                 dependencies={name: E.package_version(name) for name in ("numpy", "torch", "sentence-transformers",
                                                                          "shapely", "pyproj", "pyshp")}))
    print(f"Expansion embedded {len(raw)} reviews from {len(by_business)} businesses in {len(county_rows)} counties")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", default="New_York")
    parser.add_argument("--state-fips", default="36")
    parser.add_argument("--tiger", type=Path, default=ROOT / "data/raw/tl_2026_us_county/tl_2026_us_county.shp")
    parser.add_argument("--businesses-per-county", type=int, default=45)
    parser.add_argument("--reviews-per-business", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--extract-only", action="store_true")
    stage.add_argument("--reuse-extract", action="store_true")
    args = parser.parse_args()
    D.require(min(args.businesses_per_county, args.reviews_per_business, args.batch_size) > 0,
              "Sampling options and batch size must be positive")
    out = ROOT / "data" / "processed" / (
        f"expansion_{args.state}_{args.state_fips}_{args.seed}_{args.businesses_per_county}x{args.reviews_per_business}"
    )
    out.mkdir(parents=True, exist_ok=True)
    if not args.reuse_extract:
        D.require(not (out / "extraction.json").exists(), "Extraction already exists. Use --reuse-extract.")
        raw = ROOT / "data" / "raw"
        extract(args, out, raw / f"meta-{args.state}.json.gz", raw / f"review-{args.state}.json.gz")
    if not args.extract_only:
        D.require(not (out / "embedding_manifest.json").exists(), "Embeddings already exist for this run")
        embed(args, out)


if __name__ == "__main__":
    main()
