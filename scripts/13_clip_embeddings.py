#!/usr/bin/env python3
"""Step 7. Deterministic CLIP text and cached-image pilot."""
import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

A = __import__("12_anchor_validation")
D, S, E, ROOT = A.D, A.S, A.E, A.ROOT
PRE = A.load_script("03_preprocess.py")
MODEL = "openai/clip-vit-base-patch32"
REVISION = "bf8895cff1da285aa497db31204d14464adcaa7c"
WEIGHTS_SHA256 = "99d28a652e6ec46629ab7047a0ac82c69b1fe11e0ce672c43af65d3a9a3fc05d"
MODALITIES = ("text", "paired_text", "image", "paired_image", "fused")


def inventory(state, records, crosswalk):
    """Link sampled URLs by exact source line; audit duplicates and failed decodes."""
    path = ROOT / "results" / "tables" / f"image_validation_{state}.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        attempts = list(csv.DictReader(handle))
    urls = {row["url"] for row in attempts}
    links = defaultdict(list)
    all_urls = set()
    for line, record in records.items():
        review_urls = set(PRE.image_urls(record.get("pics")))
        all_urls.update(review_urls)
        for url in review_urls & urls:
            links[url].append(line)

    audit, decoded = [], defaultdict(list)
    for row in attempts:
        url = row["url"]
        lines = links[url]
        local = ROOT / "data" / "processed" / "sample_images" / Path(row["saved_path"]).name
        item = dict(url=url, source_lines=";".join(map(str, lines)), source_line="",
                    gmap_id="", county_fips="", filename=local.name if row["saved_path"] else "",
                    width="", height="", sha256="", status="")
        audit.append(item)
        if len(lines) != 1:
            item["status"] = "ambiguous_link" if lines else "unlinked_url"
            continue
        line = lines[0]
        business = records[line]["gmap_id"]
        county = crosswalk.get(business, {})
        item.update(source_line=line, gmap_id=business, county_fips=county.get("county_fips") or "")
        if county.get("match_status") != "matched":
            item["status"] = "unmapped_business"
        elif row["success"].lower() != "true" or not local.is_file():
            item["status"] = "missing_or_failed_download"
        else:
            try:
                with Image.open(local) as image:
                    rgb = ImageOps.exif_transpose(image).convert("RGB")
                    item.update(width=rgb.width, height=rgb.height, sha256=S.sha256_file(local))
                    pixels = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
                    decoded[pixels].append(item)
            except (OSError, ValueError, Image.DecompressionBombError):
                item["status"] = "decode_failure"

    for items in decoded.values():
        items.sort(key=lambda item: (item["source_line"], item["url"]))
        if len({item["source_line"] for item in items}) > 1:
            for item in items:
                item["status"] = "duplicate_cross_review"
        else:
            items[0]["status"] = "usable"
            for item in items[1:]:
                item["status"] = "duplicate_within_review"
    return audit, len(all_urls)


def balanced_sample(index, n_per_county, seed):
    rng = np.random.default_rng(seed)
    by_county = defaultdict(list)
    for i, row in enumerate(index):
        by_county[row["county_fips"]].append(i)
    return sorted(int(i) for _, rows in sorted(by_county.items())
                  for i in rng.choice(rows, min(n_per_county, len(rows)), replace=False))


def encode(model, processor, mode, records, batch_size, torch):
    """Return unit CLIP projections, counting text longer than the model context."""
    result, truncated = [], 0
    limit = model.config.text_config.max_position_embeddings
    for i in range(0, len(records), batch_size):
        batch = records[i:i + batch_size]
        with torch.inference_mode():
            if mode == "text":
                lengths = processor.tokenizer(batch, return_length=True, verbose=False)["length"]
                truncated += sum(length > limit for length in lengths)
                inputs = processor.tokenizer(batch, padding=True, truncation=True, max_length=limit,
                                             return_tensors="pt")
                output = model.get_text_features(**inputs)
            else:
                images = []
                for path in batch:
                    with Image.open(path) as image:
                        images.append(ImageOps.exif_transpose(image).convert("RGB"))
                output = model.get_image_features(**processor.image_processor(images, return_tensors="pt"))
            features = output if torch.is_tensor(output) else output.pooler_output
            vectors, _ = E.l2_normalize_rows(features.float().cpu().numpy())
            result.append(vectors.astype(np.float32))
    vectors = np.concatenate(result)
    D.require(vectors.shape == (len(records), model.config.projection_dim), "Invalid CLIP shape")
    D.compare({}, "CLIP unit rows", np.linalg.norm(vectors, axis=1), np.ones(len(records)), 2e-7)
    return vectors, truncated


def county_scores(index, text_ids, text, image_rows, images, anchors, include_text):
    """Average images per review, then reviews per business, then businesses per county."""
    text_by_line = {index[i]["source_line"]: vector for i, vector in zip(text_ids, text)}
    images_by_line = defaultdict(list)
    for row, vec in zip(image_rows, images):
        images_by_line[row["source_line"]].append(vec)
    records = {row["source_line"]: row for row in index}
    image_records = {row["source_line"]: row for row in image_rows}
    image_counts = defaultdict(Counter)
    business = {mode: defaultdict(list) for mode in MODALITIES}
    for line in include_text:
        row = records[line]
        business["text"][(row["county_fips"], row["gmap_id"])].append(text_by_line[line])
    for line, vectors in images_by_line.items():
        row = image_records[line]
        key = row["county_fips"], row["gmap_id"]
        image_mean = np.mean(vectors, axis=0, dtype=np.float64)
        business["image"][key].append(image_mean)
        image_counts["image"][key[0]] += len(vectors)
        if line in text_by_line:
            business["paired_image"][key].append(image_mean)
            image_counts["paired_image"][key[0]] += len(vectors)
            image_counts["fused"][key[0]] += len(vectors)
            business["paired_text"][key].append(text_by_line[line])
            business["fused"][key].append((text_by_line[line] + image_mean) / 2)
    rows = []
    for mode, businesses in business.items():
        by_county = defaultdict(list)
        for (fips, _), values in sorted(businesses.items()):
            by_county[fips].append((np.mean(values, axis=0, dtype=np.float64), len(values)))
        for fips, groups in sorted(by_county.items()):
            vectors, counts = zip(*groups)
            vec = np.mean(vectors, axis=0)
            scores = D.score_means(vec[None, :], anchors)[0]
            D.validate_ranges(scores, anchors)
            rows.append(dict(modality=mode, county_fips=fips, n_businesses=len(groups),
                             n_reviews=sum(counts),
                             n_images=image_counts[mode][fips],
                             **dict(zip(D.METRICS, scores))))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", default="New_York")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reviews-per-county", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--inventory-only", action="store_true")
    args = parser.parse_args()
    D.require(args.reviews_per_county > 0 and args.batch_size > 0, "Batch and review counts must be positive")
    suffix = "_smoke" if args.smoke else "_inventory" if args.inventory_only else ""
    out = ROOT / "results" / "tables" / f"clip_{args.state}{suffix}"
    out.mkdir(parents=True, exist_ok=True)
    paths = E.input_paths(args.state)
    records = dict(E.iter_jsonl(paths["reviews"]))
    crosswalk = E.load_keyed_jsonl(paths["crosswalk"], "crosswalk")
    index = E.load_index(S.input_paths(args.state)["review_index"])
    for i, row in enumerate(index):
        D.require(i == row["row_index"] and records[row["source_line"]]["gmap_id"] == row["gmap_id"]
                  and crosswalk[row["gmap_id"]]["county_fips"] == row["county_fips"], "CLIP join mismatch")
    audit, n_urls = inventory(args.state, records, crosswalk)
    D.write_csv(out / "image_inventory.csv", audit)
    manifest = dict(state=args.state, model=MODEL, revision=REVISION, seed=args.seed,
                    retained_unique_urls=n_urls, unattempted_urls=n_urls - len(audit), image_status=dict(Counter(r["status"] for r in audit)))
    S.write_json(out / "manifest.json", manifest)
    if args.inventory_only:
        return
    import torch
    from transformers import CLIPModel, CLIPProcessor

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    checkpoint = ROOT / "data" / "raw" / "research_clip"
    D.require(S.sha256_file(checkpoint / "model.safetensors") == WEIGHTS_SHA256, "CLIP weights hash mismatch")
    model = CLIPModel.from_pretrained(checkpoint, local_files_only=True, use_safetensors=True).eval()
    processor = CLIPProcessor.from_pretrained(checkpoint, local_files_only=True)
    image_rows = [item for item in audit if item["status"] == "usable"]
    if args.smoke:
        image_rows = image_rows[:8]
    positions = {row["source_line"]: i for i, row in enumerate(index)}
    sample_ids = balanced_sample(index, 2 if args.smoke else args.reviews_per_county, args.seed)
    text_ids = sorted(set(sample_ids) | {positions[item["source_line"]] for item in image_rows
                                        if item["source_line"] in positions})
    texts = [records[index[i]["source_line"]]["text"].strip() for i in text_ids]
    batch = args.batch_size
    text, truncated = encode(model, processor, "text", texts, batch, torch)
    images, _ = encode(model, processor, "image",
                       [ROOT / "data" / "processed" / "sample_images" / item["filename"]
                        for item in image_rows], batch, torch)
    anchors, anchor_truncated = encode(model, processor, "text", [S.POSITIVE_TEXT, S.NEGATIVE_TEXT], batch, torch)
    repeated, _ = encode(model, processor, "text", [S.POSITIVE_TEXT, S.NEGATIVE_TEXT], batch, torch)
    D.compare({}, "CLIP anchor repeat", anchors, repeated, 1e-6)
    broad_lines = {index[i]["source_line"] for i in sample_ids}
    scores = county_scores(index, text_ids, text, image_rows, images, anchors, sorted(broad_lines))
    raw_mini = np.load(S.input_paths(args.state)["review_embeddings"], mmap_mode="r")
    with np.load(S.output_paths(args.state)["anchors"]) as archive:
        mini_anchors = np.stack([archive[f"{p}_embedding"] for p in ("positive", "negative")])
    mini_text, _ = E.l2_normalize_rows(raw_mini[text_ids])
    mini = county_scores(index, text_ids, mini_text, [], [], mini_anchors, sorted(broad_lines))
    mini_pairs = county_scores(index, text_ids, mini_text, [], [], mini_anchors,
                               sorted({r["source_line"] for r in image_rows} & positions.keys()))
    for group, label in ((mini, "minilm_text_matched"), (mini_pairs, "minilm_paired_text")):
        for row in group:
            row["modality"] = label
    scores += mini + mini_pairs
    comparisons = []
    for left, right in (("minilm_text_matched", "text"), ("minilm_paired_text", "paired_text"),
                        ("paired_text", "fused"), ("paired_image", "fused"), ("paired_image", "paired_text")):
        x, y = ({r["county_fips"]: r["difference_score"] for r in scores if r["modality"] == mode}
                for mode in (left, right))
        overlap = sorted(x.keys() & y.keys())
        _, rho = A.correlations(np.array([x[k] for k in overlap]), np.array([y[k] for k in overlap]))
        comparisons.append(dict(left=left, right=right, n_counties=len(overlap), spearman=rho))
    D.write_csv(out / "county_scores.csv", scores)
    D.write_csv(out / "rank_comparisons.csv", comparisons)
    D.write_csv(out / "text_index.csv", [dict(clip_row=j, in_broad_sample=index[i]["source_line"] in broad_lines,
                                            **index[i]) for j, i in enumerate(text_ids)])
    D.write_csv(out / "image_index.csv", [dict(clip_row=j, **item) for j, item in enumerate(image_rows)])
    np.savez(out / "unit_embeddings.npz", text=text, image=images, anchors=anchors)
    manifest.update(sampled_text_reviews=len(sample_ids), encoded_unique_text_reviews=len(text_ids),
                    encoded_images=len(images), paired_reviews=len({r["source_line"] for r in image_rows} & positions.keys()),
                    context_length=model.config.text_config.max_position_embeddings,
                    projection_dim=model.config.projection_dim, truncated_text_reviews=truncated,
                    truncated_anchors=anchor_truncated, batch_size=batch, weights_sha256=WEIGHTS_SHA256,
                    dependencies={name: E.package_version(name) for name in ("torch", "transformers", "numpy", "Pillow")})
    S.write_json(out / "manifest.json", manifest)
    print(manifest)


if __name__ == "__main__":
    main()
