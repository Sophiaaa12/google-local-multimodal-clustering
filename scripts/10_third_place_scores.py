#!/usr/bin/env python3
"""Cosine similarity between county embeddings and two third-place anchors.

The advisors asked for cosine similarity between each county mean and a
positive and a negative third-place reference sentence. This script scores
counties that already have MiniLM means. It does not re-encode reviews.

The difference score, positive_similarity - negative_similarity, is an
exploratory contrast for this project. A small gap is not a validated
difference in community cohesion or third-place quality. The low-sample flag
is a descriptive label. It does not remove a county or change its score.

Anchor sentences are encoded with the same raw MiniLM path as the reviews:
the checkpoint Normalize module is skipped, and encode is called with
normalize_embeddings=False. Cosine similarity then divides each vector by its
own norm, so a unit-length copy of an anchor yields the same score.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
POSITIVE_TEXT = (
    "An inclusive, comfortable neighborhood hangout where regulars, friends, "
    "and locals linger, talk, and build community."
)
NEGATIVE_TEXT = (
    "A rushed, impersonal space where customers quickly transact and leave, "
    "with little interaction or sense of belonging."
)
ANCHORS = (
    {"anchor_id": "positive_third_place", "polarity": "positive", "text": POSITIVE_TEXT},
    {"anchor_id": "negative_third_place", "polarity": "negative", "text": NEGATIVE_TEXT},
)
# Same Census county FIPS used to label the five boroughs in the crosswalk.
# Scoring does not drop counties outside this set.
NYC_FIVE_BOROUGHS = {
    "36005": "Bronx",
    "36047": "Kings",
    "36061": "New York",
    "36081": "Queens",
    "36085": "Richmond",
}
LOW_SAMPLE_BUSINESSES_BELOW = 30
LOW_SAMPLE_REVIEWS_BELOW = 100
COSINE_ABS_TOL = 1e-5
REENCODE_ABS_TOL = 1e-5
PURE_PYTHON_ABS_TOL = 1e-10
FLOAT32_NORM_ABS_TOL = 1e-5


def load_embedding_module():
    path = ROOT / "scripts" / "04_embeddings.py"
    spec = importlib.util.spec_from_file_location("review_embeddings", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EMB = load_embedding_module()


def check(checks, name, passed, detail):
    checks.append({"name": name, "passed": bool(passed), "detail": detail})
    return bool(passed)


def rel(path):
    path = Path(path)
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_paths(state):
    return {
        "county_embeddings": ROOT / "data" / "processed" / f"county_embeddings_{state}.npz",
        "embedding_summary": ROOT / "results" / "tables" / f"embedding_summary_{state}.json",
        "review_embeddings": ROOT / "data" / "processed" / f"review_embeddings_{state}.npy",
        "review_index": ROOT / "data" / "processed" / f"review_embedding_index_{state}.jsonl",
    }


def output_paths(state):
    tables = ROOT / "results" / "tables"
    return {
        "scores_csv": tables / f"third_place_scores_{state}.csv",
        "scores_json": tables / f"third_place_scores_{state}.json",
        "anchors": tables / "third_place_anchor_embeddings.npz",
    }


def cosine_python(left, right):
    """Cosine similarity with math.sqrt. This is the independent reference."""
    left = [float(value) for value in left]
    right = [float(value) for value in right]
    if len(left) != len(right) or not left:
        raise ValueError("cosine vectors must be the same non-empty length")
    dot = 0.0
    left_sq = 0.0
    right_sq = 0.0
    for left_value, right_value in zip(left, right):
        if not math.isfinite(left_value) or not math.isfinite(right_value):
            raise ValueError("cosine vector has NaN or Inf")
        dot += left_value * right_value
        left_sq += left_value * left_value
        right_sq += right_value * right_value
    left_norm = math.sqrt(left_sq)
    right_norm = math.sqrt(right_sq)
    if left_norm == 0.0 or right_norm == 0.0:
        raise ValueError("cosine vector has zero L2 norm")
    return dot / (left_norm * right_norm)


def cosine_rows(rows, anchor):
    """Cosine of each row with one anchor. Both sides are scaled in float64."""
    matrix = np.asarray(rows, dtype=np.float64)
    vector = np.asarray(anchor, dtype=np.float64).reshape(-1)
    if matrix.ndim != 2 or matrix.shape[1] != vector.shape[0] or matrix.shape[0] == 0:
        raise ValueError("expected rows shaped (n, d) and an anchor of length d")
    if not np.isfinite(matrix).all() or not np.isfinite(vector).all():
        raise ValueError("cosine input has NaN or Inf")
    row_norms = np.linalg.norm(matrix, axis=1)
    anchor_norm = float(np.linalg.norm(vector))
    if anchor_norm == 0.0 or np.any(row_norms == 0.0):
        raise ValueError("cosine vector has zero L2 norm")
    # An explicit sum avoids a BLAS matmul warning on subnormal MiniLM
    # components. The pure-Python cosine check still has to match this result.
    dots = np.sum(matrix * vector, axis=1)
    return dots / (row_norms * anchor_norm)


def difference_scores(positive, negative):
    positive = np.asarray(positive, dtype=np.float64)
    negative = np.asarray(negative, dtype=np.float64)
    if positive.shape != negative.shape:
        raise ValueError("positive and negative similarities have different shapes")
    return positive - negative


def describe(values):
    """Population mean and standard deviation of the observed scores."""
    values = [float(value) for value in values]
    count = len(values)
    if count == 0:
        raise ValueError("cannot describe an empty score list")
    mean = sum(values) / count
    variance = sum((value - mean) ** 2 for value in values) / count
    low = min(values)
    high = max(values)
    return {
        "n_counties": count,
        "min": low,
        "max": high,
        "mean": mean,
        "std": math.sqrt(variance),
        "std_ddof": 0,
        "spread": high - low,
    }


def is_low_sample(n_businesses_total, n_reviews_embedded):
    return (
        int(n_businesses_total) < LOW_SAMPLE_BUSINESSES_BELOW
        or int(n_reviews_embedded) < LOW_SAMPLE_REVIEWS_BELOW
    )


def run_synthetic_tests(checks):
    """Check the cosine implementation against pure Python, without a model."""
    county = [2.0, 0.0]
    positive = [1.0, 1.0]
    negative = [0.0, 5.0]
    expected_positive = 1.0 / math.sqrt(2.0)
    expected_negative = 0.0
    produced_positive = float(cosine_rows([county], positive)[0])
    produced_negative = float(cosine_rows([county], negative)[0])
    manual_positive = cosine_python(county, positive)
    manual_negative = cosine_python(county, negative)
    scaled = float(cosine_rows([county], [7.0, 7.0])[0])
    non_unit = float(cosine_rows([[3.0, 4.0]], [6.0, 8.0])[0])
    identity = cosine_python([0.2, -0.4, 0.1], [0.2, -0.4, 0.1])
    orthogonal = cosine_python([1.0, 0.0], [0.0, 4.0])
    values_ok = (
        abs(produced_positive - expected_positive) <= PURE_PYTHON_ABS_TOL
        and abs(manual_positive - expected_positive) <= PURE_PYTHON_ABS_TOL
        and abs(produced_positive - manual_positive) <= PURE_PYTHON_ABS_TOL
        and abs(produced_negative - expected_negative) <= PURE_PYTHON_ABS_TOL
        and abs(manual_negative - expected_negative) <= PURE_PYTHON_ABS_TOL
        and abs(scaled - expected_positive) <= PURE_PYTHON_ABS_TOL
        and abs(non_unit - 1.0) <= PURE_PYTHON_ABS_TOL
        and abs(identity - 1.0) <= PURE_PYTHON_ABS_TOL
        and abs(orthogonal - 0.0) <= PURE_PYTHON_ABS_TOL
    )
    check(
        checks,
        "synthetic_cosine_matches_pure_python",
        values_ok,
        (
            f"positive={produced_positive} expected={expected_positive} "
            f"negative={produced_negative} scaled={scaled} non_unit={non_unit}"
        ),
    )
    zero_rejected = False
    try:
        cosine_python([0.0, 0.0], [1.0, 0.0])
    except ValueError:
        zero_rejected = True
    zero_rows_rejected = False
    try:
        cosine_rows([[0.0, 1.0], [0.0, 0.0]], [1.0, 0.0])
    except ValueError:
        zero_rows_rejected = True
    check(
        checks,
        "synthetic_zero_vector_rejected",
        zero_rejected and zero_rows_rejected,
        f"python_rejected={zero_rejected} rows_rejected={zero_rows_rejected}",
    )
    produced_difference = float(difference_scores([produced_positive], [produced_negative])[0])
    check(
        checks,
        "synthetic_difference_is_subtraction",
        abs(produced_difference - (produced_positive - produced_negative)) <= PURE_PYTHON_ABS_TOL
        and abs(produced_difference - expected_positive) <= PURE_PYTHON_ABS_TOL,
        f"difference={produced_difference}",
    )


def load_county_matrix(path):
    with np.load(path) as archive:
        required = {
            "county_fips",
            "county_name",
            "state_fips",
            "embeddings",
            "n_businesses_total",
            "n_businesses_with_text",
            "n_reviews_embedded",
            "l2_norm",
            "aggregation",
        }
        missing = sorted(required.difference(archive.files))
        if missing:
            raise SystemExit(f"{path} is missing arrays: {missing}")
        rows = []
        fips = [str(value) for value in archive["county_fips"].tolist()]
        names = [str(value) for value in archive["county_name"].tolist()]
        states = [str(value) for value in archive["state_fips"].tolist()]
        embeddings = np.array(archive["embeddings"], dtype=np.float32, copy=True)
        businesses = [int(value) for value in archive["n_businesses_total"].tolist()]
        businesses_with_text = [int(value) for value in archive["n_businesses_with_text"].tolist()]
        reviews = [int(value) for value in archive["n_reviews_embedded"].tolist()]
        norms = [float(value) for value in archive["l2_norm"].tolist()]
        aggregation = str(archive["aggregation"])
        count = len(fips)
        if not (
            len(names) == len(states) == embeddings.shape[0] == len(businesses)
            == len(businesses_with_text) == len(reviews) == len(norms) == count
        ):
            raise SystemExit(f"{path} arrays do not share one county length")
        for index in range(count):
            rows.append(
                {
                    "county_fips": fips[index],
                    "county_name": names[index],
                    "state_fips": states[index],
                    "n_businesses_total": businesses[index],
                    "n_businesses_with_text": businesses_with_text[index],
                    "n_reviews_embedded": reviews[index],
                    "county_l2_norm": norms[index],
                    "embedding": embeddings[index],
                }
            )
    return rows, aggregation, embeddings


def resolve_snapshot(revision):
    """Return the local Hugging Face snapshot for this revision.

    This checkpoint leaves config._commit_hash empty, including after
    SentenceTransformer(..., revision=...). The snapshot directory name is
    the revision that was actually loaded.
    """
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit(
            "huggingface_hub is not installed. No fallback model was loaded."
        ) from exc
    try:
        path = snapshot_download(
            repo_id=EMB.MODEL_NAME,
            revision=revision,
            local_files_only=True,
        )
    except Exception:
        path = snapshot_download(repo_id=EMB.MODEL_NAME, revision=revision)
    snapshot = Path(path)
    if snapshot.name != revision:
        raise SystemExit(
            f"Resolved snapshot {snapshot} is not revision {revision}. "
            "No fallback model was loaded."
        )
    return snapshot


def load_pinned_model(device, revision):
    """Load the Step 3C checkpoint. load_model() does not pin a revision."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit(
            "sentence-transformers is not installed. "
            "Install the versions listed in requirements.txt. "
            "This script does not substitute another embedding model."
        ) from exc
    snapshot = resolve_snapshot(revision)
    try:
        model = SentenceTransformer(str(snapshot), device=device)
    except Exception as exc:
        raise SystemExit(
            f"Failed to load {EMB.MODEL_NAME} from {snapshot} on device {device}. "
            "No fallback model was loaded. "
            f"Underlying error: {exc}"
        ) from exc
    if hasattr(model, "get_embedding_dimension"):
        dimension = int(model.get_embedding_dimension())
    else:
        dimension = int(model.get_sentence_embedding_dimension())
    if dimension != EMB.EMBEDDING_DIM:
        raise SystemExit(
            f"{EMB.MODEL_NAME} reported dimension {dimension}, expected {EMB.EMBEDDING_DIM}. "
            "No fallback model was loaded."
        )
    return model, dimension, snapshot


def revision_evidence(model, snapshot):
    evidence = {"resolved_snapshot": str(snapshot)}
    try:
        auto_model = getattr(model[0], "auto_model", None)
        config = getattr(auto_model, "config", None)
        evidence["config_commit_hash"] = getattr(config, "_commit_hash", None)
        evidence["name_or_path"] = getattr(auto_model, "name_or_path", None)
    except Exception as exc:
        evidence["error"] = str(exc)
    return evidence


def revision_matches(evidence, revision):
    """The loaded directory must be the pinned snapshot.

    A populated config commit that disagrees with that directory is a failure.
    An empty commit is expected for this checkpoint and is not used as a pass.
    """
    snapshot = evidence.get("resolved_snapshot") or ""
    commit = evidence.get("config_commit_hash")
    if commit and commit != revision:
        return False
    return Path(snapshot).name == revision


def normalize_forward_names(model):
    """Names of the Normalize callables currently installed.

    Bound-method identity changes on every lookup, so restoration is checked
    by the underlying function name.
    """
    names = []
    for module in model:
        if type(module).__name__ != "Normalize":
            continue
        forward = module.forward
        func = getattr(forward, "__func__", forward)
        names.append(getattr(func, "__qualname__", getattr(func, "__name__", type(func).__name__)))
    return names


def normalize_is_checkpoint(model):
    names = normalize_forward_names(model)
    return bool(names) and all("Normalize.forward" in name and "passthrough" not in name for name in names)


def encode_with_checkpoint_normalize(model, texts, batch_size, device):
    """Encode without skipping Normalize, and without a second normalization."""
    try:
        encoded = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=False,
            device=device,
        )
    except Exception as exc:
        raise SystemExit(
            f"Checkpoint-normalized inference failed. No fallback model was used. Underlying error: {exc}"
        ) from exc
    matrix = np.asarray(encoded, dtype=np.float32)
    if matrix.shape != (len(texts), EMB.EMBEDDING_DIM):
        raise SystemExit(
            f"Checkpoint-normalized encoder returned shape {matrix.shape}, "
            f"expected {(len(texts), EMB.EMBEDDING_DIM)}."
        )
    return matrix


def token_lengths(model, texts):
    tokenizer = model.tokenizer
    limit = int(model.max_seq_length)
    previous_limit = tokenizer.model_max_length
    tokenizer.model_max_length = max(int(previous_limit), 1_000_000)
    try:
        encoded = tokenizer(
            list(texts),
            add_special_tokens=True,
            truncation=False,
            padding=False,
        )
        lengths = [len(token_ids) for token_ids in encoded["input_ids"]]
    finally:
        tokenizer.model_max_length = previous_limit
    return lengths, limit


def score_counties(rows, positive_anchor, negative_anchor):
    matrix = np.stack([row["embedding"] for row in rows])
    positive = cosine_rows(matrix, positive_anchor)
    negative = cosine_rows(matrix, negative_anchor)
    difference = difference_scores(positive, negative)
    scored = []
    for index, row in enumerate(rows):
        scored.append(
            {
                "county_fips": row["county_fips"],
                "county_name": row["county_name"],
                "state_fips": row["state_fips"],
                "n_businesses_total": row["n_businesses_total"],
                "n_businesses_with_text": row["n_businesses_with_text"],
                "n_reviews_embedded": row["n_reviews_embedded"],
                "county_l2_norm": row["county_l2_norm"],
                "positive_similarity": float(positive[index]),
                "negative_similarity": float(negative[index]),
                "difference_score": float(difference[index]),
                "low_sample": is_low_sample(row["n_businesses_total"], row["n_reviews_embedded"]),
            }
        )
    return scored


def pure_python_max_abs(rows, positive_anchor, negative_anchor, scored):
    max_abs = 0.0
    for row, record in zip(rows, scored):
        manual_positive = cosine_python(row["embedding"], positive_anchor)
        manual_negative = cosine_python(row["embedding"], negative_anchor)
        max_abs = max(
            max_abs,
            abs(manual_positive - record["positive_similarity"]),
            abs(manual_negative - record["negative_similarity"]),
            abs((manual_positive - manual_negative) - record["difference_score"]),
        )
    return max_abs


def group_summary(scored, predicate):
    chosen = [row for row in scored if predicate(row)]
    stats = describe([row["difference_score"] for row in chosen])
    stats["mean_positive_similarity"] = sum(row["positive_similarity"] for row in chosen) / len(chosen)
    stats["mean_negative_similarity"] = sum(row["negative_similarity"] for row in chosen) / len(chosen)
    stats["counties"] = [
        {
            "county_fips": row["county_fips"],
            "county_name": row["county_name"],
            "state_fips": row["state_fips"],
            "difference_score": row["difference_score"],
            "low_sample": row["low_sample"],
        }
        for row in chosen
    ]
    return stats


def write_scores_csv(path, scored):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "county_fips",
        "county_name",
        "state_fips",
        "n_businesses_total",
        "n_businesses_with_text",
        "n_reviews_embedded",
        "county_l2_norm",
        "positive_similarity",
        "negative_similarity",
        "difference_score",
        "low_sample",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in scored:
            payload = dict(row)
            for key in ("county_l2_norm", "positive_similarity", "negative_similarity", "difference_score"):
                payload[key] = format(payload[key], ".17g")
            payload["low_sample"] = "true" if row["low_sample"] else "false"
            writer.writerow(payload)


def write_anchor_npz(path, raw_anchors, norms):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        positive_embedding=raw_anchors[0].astype(np.float32, copy=False),
        negative_embedding=raw_anchors[1].astype(np.float32, copy=False),
        positive_text=np.array(POSITIVE_TEXT),
        negative_text=np.array(NEGATIVE_TEXT),
        model_name=np.array(EMB.MODEL_NAME),
        revision=np.array(EXPECTED_REVISION),
        raw_output=np.array(
            "skip checkpoint Normalize module, then encode with normalize_embeddings=False"
        ),
        positive_l2_norm=np.array(norms[0], dtype=np.float64),
        negative_l2_norm=np.array(norms[1], dtype=np.float64),
    )


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def validate(checks, state, rows, aggregation, summary, scored, raw_anchors, normalized_anchors, reencoded, evidence):
    check(
        checks,
        "model_revision_pinned",
        revision_matches(evidence, EXPECTED_REVISION)
        and summary["model"]["revision"] == EXPECTED_REVISION
        and summary["model"]["name"] == EMB.MODEL_NAME,
        (
            f"expected={EXPECTED_REVISION} summary={summary['model']['revision']} "
            f"config_commit_hash={evidence.get('config_commit_hash')} "
            f"name_or_path={evidence.get('name_or_path')}"
        ),
    )
    check(
        checks,
        "embedding_dimension",
        raw_anchors.shape == (2, EMB.EMBEDDING_DIM)
        and normalized_anchors.shape == raw_anchors.shape
        and all(row["embedding"].shape == (EMB.EMBEDDING_DIM,) for row in rows),
        f"anchors={tuple(raw_anchors.shape)} counties={len(rows)} dim={EMB.EMBEDDING_DIM}",
    )
    check(
        checks,
        "aggregation_metadata",
        aggregation == EMB.AGGREGATION == summary["methodology"]["county_aggregation"]
        and summary["methodology"]["county_mean_l2_normalized_before_save"] is False,
        f"aggregation={aggregation}",
    )

    summary_counties = [
        county for county in summary["counties"] if county.get("included_in_county_matrix")
    ]
    metadata_failures = []
    if [row["county_fips"] for row in rows] != [county["county_fips"] for county in summary_counties]:
        metadata_failures.append("fips_order")
    for row, county in zip(rows, summary_counties):
        comparisons = (
            ("county_name", row["county_name"], county["county_name"]),
            ("state_fips", row["state_fips"], county["state_fips"]),
            ("n_businesses_total", row["n_businesses_total"], county["n_businesses_total"]),
            ("n_businesses_with_text", row["n_businesses_with_text"], county["n_businesses_with_text"]),
            ("n_reviews_embedded", row["n_reviews_embedded"], county["n_reviews_embedded"]),
        )
        for label, produced, expected in comparisons:
            if produced != expected:
                metadata_failures.append(f"{row['county_fips']}:{label}")
        if abs(row["county_l2_norm"] - float(county["l2_norm"])) > 1e-12:
            metadata_failures.append(f"{row['county_fips']}:l2_norm")
    preserved_ok = len(scored) == len(rows) == len(summary_counties)
    if state == "New_York":
        preserved_ok = preserved_ok and len(scored) == 8
        fips = {row["county_fips"] for row in scored}
        preserved_ok = preserved_ok and "34017" in fips and NYC_FIVE_BOROUGHS.keys() <= fips
    check(
        checks,
        "county_metadata_matches_summary",
        not metadata_failures,
        f"mismatches={metadata_failures[:12]}",
    )
    check(
        checks,
        "all_counties_preserved",
        preserved_ok and [row["county_fips"] for row in scored] == [row["county_fips"] for row in rows],
        f"counties={len(scored)} fips={[row['county_fips'] for row in scored]}",
    )

    flag_failures = [
        row["county_fips"]
        for row in scored
        if row["low_sample"] != is_low_sample(row["n_businesses_total"], row["n_reviews_embedded"])
    ]
    if state == "New_York":
        flagged = [row["county_fips"] for row in scored if row["low_sample"]]
        if flagged != ["34017"]:
            flag_failures.append(f"expected_only_hudson got={flagged}")
    check(
        checks,
        "low_sample_flag_matches_rule",
        not flag_failures and all(row["county_fips"] for row in scored),
        (
            f"rule=n_businesses_total<{LOW_SAMPLE_BUSINESSES_BELOW} or "
            f"n_reviews_embedded<{LOW_SAMPLE_REVIEWS_BELOW}; mismatches={flag_failures}"
        ),
    )

    python_gap = pure_python_max_abs(rows, raw_anchors[0], raw_anchors[1], scored)
    check(
        checks,
        "cosine_matches_pure_python",
        python_gap <= PURE_PYTHON_ABS_TOL,
        f"max_abs_diff={python_gap}",
    )
    subtraction_gap = max(
        abs(row["difference_score"] - (row["positive_similarity"] - row["negative_similarity"]))
        for row in scored
    )
    check(
        checks,
        "difference_matches_subtraction",
        subtraction_gap <= PURE_PYTHON_ABS_TOL,
        f"max_abs_diff={subtraction_gap}",
    )

    normalized_positive = cosine_rows(np.stack([row["embedding"] for row in rows]), normalized_anchors[0])
    normalized_negative = cosine_rows(np.stack([row["embedding"] for row in rows]), normalized_anchors[1])
    cosine_gap = max(
        max(abs(float(left) - row["positive_similarity"]) for left, row in zip(normalized_positive, scored)),
        max(abs(float(left) - row["negative_similarity"]) for left, row in zip(normalized_negative, scored)),
    )
    raw_anchor_cosine = cosine_python(raw_anchors[0], raw_anchors[1])
    normalized_anchor_cosine = cosine_python(normalized_anchors[0], normalized_anchors[1])
    anchor_gap = abs(raw_anchor_cosine - normalized_anchor_cosine)
    raw_norms = [float(np.linalg.norm(raw_anchors[index].astype(np.float64))) for index in (0, 1)]
    normalized_norms = [
        float(np.linalg.norm(normalized_anchors[index].astype(np.float64))) for index in (0, 1)
    ]
    normalized_are_units = all(abs(norm - 1.0) <= 1e-5 for norm in normalized_norms)
    raw_keep_magnitude = all(abs(norm - 1.0) > 1e-3 for norm in raw_norms)
    check(
        checks,
        "raw_and_normalized_anchor_cosine_agree",
        cosine_gap <= COSINE_ABS_TOL
        and anchor_gap <= COSINE_ABS_TOL
        and normalized_are_units
        and raw_keep_magnitude,
        (
            f"max_abs_county_cosine_diff={cosine_gap} anchor_cosine_diff={anchor_gap} "
            f"raw_l2={raw_norms} normalized_l2={normalized_norms}"
        ),
    )
    reencode_gap = float(np.max(np.abs(reencoded.astype(np.float64) - raw_anchors.astype(np.float64))))
    check(
        checks,
        "reencoded_anchors_match",
        reencode_gap <= REENCODE_ABS_TOL,
        f"max_abs_diff={reencode_gap}",
    )

    finite = all(
        math.isfinite(row["positive_similarity"])
        and math.isfinite(row["negative_similarity"])
        and math.isfinite(row["difference_score"])
        and -1.0 <= row["positive_similarity"] <= 1.0
        and -1.0 <= row["negative_similarity"] <= 1.0
        and -2.0 <= row["difference_score"] <= 2.0
        for row in scored
    )
    check(checks, "scores_finite_and_bounded", finite, f"finite_and_bounded={finite}")

    norm_gap = 0.0
    for row in rows:
        recomputed = float(np.linalg.norm(row["embedding"].astype(np.float64)))
        norm_gap = max(norm_gap, abs(recomputed - row["county_l2_norm"]))
    check(
        checks,
        "saved_county_l2_close_to_float32_rows",
        norm_gap <= FLOAT32_NORM_ABS_TOL,
        (
            "Saved l2_norm is the float64 norm from before the float32 cast. "
            f"max_abs_diff_from_float32_row={norm_gap}"
        ),
    )
    return {
        "raw_anchor_l2_norm": raw_norms,
        "normalized_anchor_l2_norm": normalized_norms,
        "anchor_to_anchor_cosine": raw_anchor_cosine,
        "normalized_anchor_to_anchor_cosine": normalized_anchor_cosine,
        "max_abs_pure_python_diff": python_gap,
        "max_abs_raw_vs_normalized_cosine": cosine_gap,
        "reencode_max_abs_diff": reencode_gap,
        "max_abs_float32_norm_diff": norm_gap,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--state", default="New_York")
    parser.add_argument("--batch-size", type=int, default=EMB.DEFAULT_BATCH_SIZE)
    parser.add_argument("--device", default=EMB.DEFAULT_DEVICE, choices=("cpu", "cuda", "mps"))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be >= 1")

    checks = []
    run_synthetic_tests(checks)
    if args.self_test:
        passed = all(item["passed"] for item in checks)
        for item in checks:
            print(f"{'PASS' if item['passed'] else 'FAIL'} {item['name']}: {item['detail']}")
        if not passed:
            raise SystemExit(1)
        print("Synthetic checks passed. No model was loaded and no scores were written.")
        return

    paths_in = input_paths(args.state)
    for name, path in paths_in.items():
        if not path.exists():
            raise SystemExit(f"Missing input: {path}")
    hashes_before = {name: sha256_file(path) for name, path in paths_in.items()}
    rows, aggregation, embeddings = load_county_matrix(paths_in["county_embeddings"])
    summary = json.loads(paths_in["embedding_summary"].read_text(encoding="utf-8"))
    if summary.get("model", {}).get("revision") != EXPECTED_REVISION:
        raise SystemExit(
            "The embedding summary revision does not match the Step 3C revision "
            f"{EXPECTED_REVISION}. No anchors were encoded."
        )

    device = EMB.resolve_device(args.device)
    model, dimension, snapshot = load_pinned_model(device, EXPECTED_REVISION)
    evidence = revision_evidence(model, snapshot)
    if not revision_matches(evidence, EXPECTED_REVISION):
        raise SystemExit(
            "Loaded model revision does not match "
            f"{EXPECTED_REVISION}. Evidence: {evidence}. No scores were written."
        )
    if not normalize_is_checkpoint(model):
        raise SystemExit(
            f"{EMB.MODEL_NAME} loaded without its checkpoint Normalize forward "
            f"({normalize_forward_names(model)}). No scores were written."
        )

    texts = [anchor["text"] for anchor in ANCHORS]
    lengths, token_limit = token_lengths(model, texts)
    truncated = EMB.count_truncated(model, texts)
    raw_anchors = EMB.encode_reviews(model, texts, args.batch_size, device)
    if not normalize_is_checkpoint(model):
        raise SystemExit("Normalize.forward was not restored after raw encoding. No scores were written.")
    reencoded = EMB.encode_reviews(model, texts, args.batch_size, device)
    if not normalize_is_checkpoint(model):
        raise SystemExit("Normalize.forward was not restored after re-encoding. No scores were written.")
    normalized_anchors = encode_with_checkpoint_normalize(model, texts, args.batch_size, device)

    scored = score_counties(rows, raw_anchors[0], raw_anchors[1])
    diagnostics = validate(
        checks,
        args.state,
        rows,
        aggregation,
        summary,
        scored,
        raw_anchors,
        normalized_anchors,
        reencoded,
        evidence,
    )
    check(
        checks,
        "anchors_not_truncated",
        truncated == 0 and all(length <= token_limit for length in lengths),
        f"token_lengths={lengths} max_seq_length={token_limit} truncated={truncated}",
    )

    nyc = group_summary(scored, lambda row: row["county_fips"] in NYC_FIVE_BOROUGHS)
    surrounding = group_summary(scored, lambda row: row["county_fips"] not in NYC_FIVE_BOROUGHS)
    partition_ok = nyc["n_counties"] + surrounding["n_counties"] == len(scored)
    if args.state == "New_York":
        partition_ok = partition_ok and nyc["n_counties"] == 5 and surrounding["n_counties"] == 3
        name_ok = all(
            row["county_name"] == NYC_FIVE_BOROUGHS[row["county_fips"]]
            for row in scored
            if row["county_fips"] in NYC_FIVE_BOROUGHS
        )
        partition_ok = partition_ok and name_ok
    check(
        checks,
        "nyc_and_surrounding_partition",
        partition_ok,
        f"nyc={nyc['n_counties']} surrounding={surrounding['n_counties']}",
    )
    distribution = describe([row["difference_score"] for row in scored])
    numpy_std = float(np.std([row["difference_score"] for row in scored], ddof=0))
    check(
        checks,
        "difference_distribution_matches_numpy",
        abs(distribution["std"] - numpy_std) <= PURE_PYTHON_ABS_TOL
        and abs(distribution["spread"] - (distribution["max"] - distribution["min"])) <= PURE_PYTHON_ABS_TOL,
        f"python_std={distribution['std']} numpy_std={numpy_std} spread={distribution['spread']}",
    )

    paths_out = output_paths(args.state)
    write_scores_csv(paths_out["scores_csv"], scored)
    write_anchor_npz(paths_out["anchors"], raw_anchors, diagnostics["raw_anchor_l2_norm"])
    hashes_after = {name: sha256_file(path) for name, path in paths_in.items()}
    unchanged = hashes_before == hashes_after
    check(
        checks,
        "input_files_unchanged",
        unchanged,
        " ".join(f"{name}={hashes_before[name]}" for name in hashes_before),
    )
    passed = all(item["passed"] for item in checks)
    payload = {
        "state": args.state,
        "reading": (
            "Scores are cosine similarities between saved county means and two reference "
            "sentences. The difference is exploratory. Small numerical gaps are not validated "
            "differences in community cohesion or third-place quality."
        ),
        "model": {
            "name": EMB.MODEL_NAME,
            "revision": EXPECTED_REVISION,
            "requested_revision": EXPECTED_REVISION,
            "summary_revision": summary["model"]["revision"],
            "evidence": evidence,
            "modules": EMB.module_names(model),
            "embedding_dimension": dimension,
            "max_seq_length": int(model.max_seq_length),
            "raw_output": "skip checkpoint Normalize module, then encode with normalize_embeddings=False",
            "anchor_token_lengths": lengths,
            "n_anchors_truncated": truncated,
        },
        "dependencies": {
            "sentence_transformers": EMB.package_version("sentence-transformers"),
            "torch": EMB.package_version("torch"),
            "transformers": EMB.package_version("transformers"),
            "numpy": EMB.package_version("numpy"),
            "huggingface_hub": EMB.package_version("huggingface-hub"),
        },
        "anchors": [
            {
                "anchor_id": anchor["anchor_id"],
                "polarity": anchor["polarity"],
                "text": anchor["text"],
                "raw_l2_norm": diagnostics["raw_anchor_l2_norm"][index],
            }
            for index, anchor in enumerate(ANCHORS)
        ],
        "methodology": {
            "county_source": "saved county means; reviews were not re-encoded",
            "county_aggregation": aggregation,
            "anchor_encoding": "same raw path as scripts/04_embeddings.py encode_reviews",
            "similarity": "float64 cosine, each vector divided by its own L2 norm",
            "difference_score": "positive_similarity - negative_similarity",
            "difference_score_authority": (
                "Exploratory methodological choice. The advisors asked for cosine similarity "
                "with the two reference sentences."
            ),
            "low_sample": (
                f"Descriptive flag when n_businesses_total < {LOW_SAMPLE_BUSINESSES_BELOW} "
                f"or n_reviews_embedded < {LOW_SAMPLE_REVIEWS_BELOW}. "
                "Flagged counties stay in the output and use the same cosine formula."
            ),
            "std_ddof": 0,
        },
        "inputs": {
            name: {"path": rel(path), "sha256": hashes_before[name], "sha256_after": hashes_after[name]}
            for name, path in paths_in.items()
        },
        "diagnostics": {
            "anchor_to_anchor_cosine": diagnostics["anchor_to_anchor_cosine"],
            "difference_scores": {
                "all_counties": distribution,
                "nyc_five_counties": nyc,
                "surrounding_counties": surrounding,
            },
            "positive_similarity": describe([row["positive_similarity"] for row in scored]),
            "negative_similarity": describe([row["negative_similarity"] for row in scored]),
            **{
                key: diagnostics[key]
                for key in diagnostics
                if key != "anchor_to_anchor_cosine"
            },
        },
        "counties": scored,
        "validation": {"passed": passed, "checks": checks},
        "outputs": {
            "scores_csv": rel(paths_out["scores_csv"]),
            "scores_json": rel(paths_out["scores_json"]),
            "anchor_embeddings": rel(paths_out["anchors"]),
        },
    }
    write_json(paths_out["scores_json"], payload)
    for item in checks:
        print(f"{'PASS' if item['passed'] else 'FAIL'} {item['name']}: {item['detail']}")
    print(
        json.dumps(
            {
                "validation_passed": passed,
                "counties": len(scored),
                "anchor_to_anchor_cosine": diagnostics["anchor_to_anchor_cosine"],
                "difference_min": distribution["min"],
                "difference_max": distribution["max"],
                "difference_spread": distribution["spread"],
                "model_revision": EXPECTED_REVISION,
            },
            indent=2,
        )
    )
    print(f"Wrote {paths_out['scores_csv']}")
    print(f"Wrote {paths_out['scores_json']}")
    print(f"Wrote {paths_out['anchors']}")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
