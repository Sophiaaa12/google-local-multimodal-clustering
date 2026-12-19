"""New York score sensitivity, blinded labels and Social Capital Atlas comparisons."""
import argparse
import csv
import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
BASE = ROOT / 'results/tables/anchor_validation_New_York'
MODEL = ROOT / 'results/model_blind.csv'
DIMS = 'interaction belonging gathering lingering transactional'.split()


def keyed(path, field):
    rows = {}
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            k = row[field]
            if not k or k in rows:
                raise ValueError((path, k))
            rows[k] = row
    return rows


def unit(x):
    x = x.astype(float)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError('Invalid vectors')
    return x / norm


def rank(x):
    _, i, n = np.unique(x, return_inverse=True, return_counts=True)
    return (n.cumsum() - (n - 1) / 2)[i]


def compare(writer, scope, name, target, x, y):
    r = rho = ''
    if len(x) > 1 and np.ptp(x) and np.ptp(y):
        r = np.corrcoef(x, y)[0, 1]
        rho = np.corrcoef(rank(x), rank(y))[0, 1]
    writer.writerow([scope, name, target, len(x), r, rho])


def blind(path, directions, out):
    sheet = BASE / 'annotation_worksheet.csv'
    if path.resolve() == MODEL.resolve() and hashlib.sha256(sheet.read_bytes()).hexdigest() != (
            '967d832e0a25a4ac90734b828b8682d48b07529c8232beb333162d5ac91a30ea'):
        raise ValueError('Model labels require the original worksheet')
    key = keyed(BASE / 'annotation_key.csv', 'item_id')
    labels = keyed(path, 'item_id')
    if not key or key.keys() != labels.keys():
        raise ValueError('Label IDs do not match')
    codes = {'present': 1, 'absent': 0, 'unclear': np.nan}
    y = np.array([[codes[labels[k][d]] for d in DIMS] for k in key])
    social = np.max(y[:, :4], axis=1)
    social[(y[:, :4] == 1).any(axis=1)] = 1
    raw = np.load(DATA / 'processed/review_embeddings_New_York.npy', mmap_mode='r')
    x = unit(raw[[int(row['row_index']) for row in key.values()]])
    np.testing.assert_allclose(np.einsum("ij,j->i", x, directions['baseline']), [float(v['difference_score']) for v in key.values()], atol=1e-6)
    with (out / 'blind.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['score', 'dimension', 'present', 'absent', 'auc'])
        for name, vector in directions.items():
            scores = np.einsum("ij,j->i", x, vector)
            for d, mask in zip(DIMS + ['any_social'], [*y.T, social]):
                delta = np.subtract.outer(scores[mask == 1], scores[mask == 0])
                if d == 'transactional':
                    delta = -delta
                auc = ((delta > 0).mean() + .5 * (delta == 0).mean()) if delta.size else ''
                w.writerow([name, d, *delta.shape, auc])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels', type=Path, default=MODEL)
    args = parser.parse_args()
    out = BASE.parent / ('validation_' + args.labels.stem)
    out.mkdir(exist_ok=True)
    directions = {}
    with np.load(BASE / 'anchors.npz') as pairs:
        for name, pair in pairs.items():
            pos, neg = unit(pair)
            directions[name] = pos - neg
    # Project onto the normalized mean contrast of the three alternative pairs.
    v = unit(np.stack([a for k, a in directions.items() if k != 'baseline'])).mean(axis=0)
    directions['consensus'] = unit(v[None])[0]
    blind(args.labels, directions, out)
    atlas = keyed(DATA / 'raw/social_capital_county.csv', 'county')
    with (out / 'comparisons.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['scope', 'score', 'target', 'n', 'pearson', 'spearman'])
        for weighting in ('review_weighted', 'business_equal'):
            runs = {}
            for seed in (42, 43, 44):
                folder = DATA / f'processed/expansion_New_York_36_{seed}_45x4'
                saved = keyed(folder / 'county_scores.csv', 'county_fips')
                ids = sorted(saved)
                if len(ids) != 62 or not saved.keys() <= atlas.keys():
                    raise ValueError('Incomplete NY join')
                with np.load(folder / 'county_embeddings.npz') as archive:
                    order = np.argsort(archive['county_fips'])
                    np.testing.assert_array_equal(archive['county_fips'][order], ids)
                    x = unit(archive[weighting][order])
                scores = {k: np.einsum("ij,j->i", x, a) for k, a in directions.items()}
                np.testing.assert_allclose(scores['baseline'], [
                    float(saved[i][weighting + '_difference_score']) for i in ids], atol=1e-6)
                runs[seed] = scores
                for k, values in scores.items():
                    compare(w, weighting, k, f'baseline_{seed}', values, scores['baseline'])
            for k in directions:
                for a, b in combinations(runs, 2):
                    compare(w, weighting, k, f'{a}_vs_{b}', runs[a][k], runs[b][k])
                for field in ('ec_county', 'clustering_county', 'volunteering_rate_county'):
                    y = np.array([float(atlas[i][field] or 'nan') for i in ids])
                    ok = np.isfinite(y)
                    series = {s: runs[s][k] for s in runs}
                    series['mean'] = np.mean(list(series.values()), axis=0)
                    for s, values in series.items():
                        compare(w, weighting, k, f'{field}_{s}', values[ok], y[ok])


if __name__ == '__main__':
    main()
