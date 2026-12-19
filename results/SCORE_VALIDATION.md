# New York score validation

Keep the baseline for exploratory analysis. It ranks group activities and lingering relatively well in a small selected sample. Evidence for belonging is missing, and individual county ranks vary substantially across samples.

## Meaning

A single AI reviewer coded the 68 Step 6 texts using the annotation guidelines before seeing the item score key. One fragment was unclear. The sample was selected by baseline score strata, so these results cannot estimate population accuracy or fairly select a winning formulation. Independent human coding remains pending.

Any social evidence means interaction, belonging, gathering or lingering. AUC measures how often a positive example outranks a negative one, giving half credit for ties. The transactional test reverses the expected direction. Nine reviews showed social evidence and 58 did not.

| Formulation | Any social AUC | County Spearman vs baseline, seed 42 |
|---|---:|---:|
| Baseline | .753 | 1 |
| Paraphrase | .716 | .891 |
| Social behavior | .753 | .851 |
| Belonging | .372 | .632 |
| Consensus | .699 | .890 |

Consensus is an exploratory direction defined here as the normalized average of the three Step 6 alternative unit positive-minus-negative directions. Scores use unit review or county vectors.

Baseline gathering AUC was .839 (6 positives), lingering .880 (3), interaction .015 (1, staff chatting), and transactional .485 (2). Belonging had zero positives and no estimable AUC. These sparse counts make dimension-specific estimates fragile.

## Stability and external associations

Each draw sampled up to 45 businesses per county and four reviews per business. Across all 62 counties, review-weighted baseline Spearman correlations were .600 (42/43), .469 (42/44) and .378 (43/44). Draws may overlap.

County Spearman correlations with [Social Capital Atlas](https://www.socialcapital.org/data) measures use county FIPS and equal county weights. Mean columns average scores across seeds before ranking.

| Measure | 42 | 43 | 44 | Review mean | Equal business mean |
|---|---:|---:|---:|---:|---:|
| Economic connectedness | .008 | .009 | .066 | .002 | −.020 |
| Network clustering | .709 | .554 | .579 | .767 | .754 |
| Volunteering | .416 | .350 | .405 | .490 | .491 |

The strongest association is with network clustering. Economic connectedness shows little rank association. These exploratory correlations pool different populations and may reflect urbanicity or business mix. They cannot establish individual behavior or causality.

## Reproduce

Use the Step 6 seed 42 files. Run Step 8 for each missing seed (42, 43, 44) using the README command with the corresponding seed. Save the [county CSV](https://data.humdata.org/dataset/85ee8e10-0c66-4635-b997-79b6fad44c71/resource/ec896b64-c922-4737-b759-e4bd7f73b8cc/download/social_capital_county.csv) under `data/raw/social_capital_county.csv`. Run `python scripts/16_validate_score.py`. Detailed AUC counts and Pearson and Spearman comparisons are in `results/tables/validation_model_blind/`.

For human replication, give each reviewer only the original blank worksheet and guidelines. Lock each completed CSV before scoring with `--labels path/to/reviewer.csv`. Use unique file stems for separate outputs. Keep the model labels and score key hidden from reviewers.
