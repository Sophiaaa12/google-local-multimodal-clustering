# Google Local Multimodal Neighborhood Research

A feasibility study using UCSD Google Local Data (2021). We use reviews and a small set of photos to explore whether people describe businesses as places to gather and socialize or as places to make a quick transaction. The current pipeline produces exploratory county scores, checks their sensitivity, and links them to two Opportunity Atlas outcomes.

Source: https://mcauleylab.ucsd.edu/public_datasets/gdrive/googlelocal

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/01_download.py --state New_York --kind metadata
python scripts/02_explore.py --state New_York
python scripts/01_download.py --state New_York --kind reviews
python scripts/03_preprocess.py --state New_York --sample-size 10000 --max-reviews-per-business 20 --seed 42
python scripts/07_validate_images.py --state New_York --sample-size 200 --seed 42
```

The full New York review file is large; download only after checking disk space. The downloader supports `--kind metadata`, `reviews`, or `both`, streaming downloads and resume via HTTP Range where supported. If the server rejects a request, follow its error output rather than assuming the download completed.

`02_explore.py` creates `results/tables/metadata_summary_New_York.json`. `03_preprocess.py` draws a seeded uniform sample of businesses inside an approximate NYC bounding box (**not** census tract boundaries), then keeps at most 20 reviews per business with a seeded reservoir sample. It streams the gzipped review file and writes JSONL under `data/processed/` plus `results/tables/coverage_New_York.json`. `--max-businesses` still overrides `--sample-size` if you pass it.

`07_validate_images.py` samples image URLs from the processed reviews, downloads them with timeouts and retries, and checks that the bytes decode as images. The CSV report is `results/tables/image_validation_New_York.csv`. Saved images go to `data/processed/sample_images/`.

`08_feasibility_coverage.py` reads the processed JSONL files already on disk. It writes aggregate tables, figures, and `results/feasibility_brief_New_York.md`. It does not download data, rerun sampling, or fit embeddings. The repository has no census-tract boundaries, so the geographic summary uses an exploratory grid over the sampling box. Those cells are not neighborhoods.

Do not commit raw data, processed reviews, sample images, or personal identifiers to GitHub. Those paths are listed in `.gitignore`.

## Pipeline and results

See the [Results Summary](results/RESULTS_SUMMARY.md) for the main findings and where to find the generated outputs.

Step numbers describe the research workflow. Script numbers follow the order in which scripts were added.

| Step | What we did | Result |
|---|---|---|
| 1 · Sample reviews | Sampled businesses inside a New York City bounding box and kept up to 20 reviews per business. [Preprocessing](scripts/03_preprocess.py) | 10,000 businesses and 139,727 retained reviews. |
| 2 · Map businesses | Used business coordinates and Census TIGER/Line county boundaries to assign county FIPS codes. [County crosswalk](scripts/09_county_crosswalk.py) | All 10,000 businesses matched across eight counties, including Hudson, NJ. |
| 3 · Embed text | Ran pretrained MiniLM on each usable review. Saved one 384-dimensional vector per review and averaged unit review vectors within each county. [MiniLM embeddings](scripts/04_embeddings.py) | 138,898 review embeddings from 9,820 businesses with usable text. |
| 4 · Score counties | Compared each county mean vector to a positive gathering-place description and a negative quick-transaction description. Both descriptions were encoded with the same MiniLM checkpoint. [Anchor scoring](scripts/10_third_place_scores.py) | Eight baseline scores. Hudson was flagged for low coverage with two businesses and 26 reviews. |
| 5 · Check aggregation | Scored individual reviews and businesses, then compared giving each review equal weight with giving each business equal weight at the county level. [Diagnostics](scripts/11_third_place_diagnostics.py) | In all seven counties outside Hudson, the middle 50% of business scores crossed zero. County score signs stayed the same under both weighting rules, while some ranks changed. |
| 6 · Check anchor wording | Re-scored the same vectors with three alternate prompt pairs. Prepared a blind review worksheet. [Anchor validation](scripts/12_anchor_validation.py) | County Spearman rank correlation with the baseline was 0.905 for a close paraphrase and −0.238 for a pair focused on belonging. Each alternate pair preserved only four of eight county score signs. The 68-review worksheet is awaiting human labels. |
| 7 · Pilot CLIP | Encoded text and cached photos in CLIP's shared space. Averaged photos within each review and fused text and images for reviews with both. [CLIP](scripts/13_clip_embeddings.py) | 1,984 encoded texts and 191 images, with 168 paired reviews across seven counties. The image results are exploratory because coverage is sparse and uneven. |
| 8 · Expand statewide | Drew a separate sample of 45 businesses per New York county and kept up to four usable reviews per business. [Geographic expansion](scripts/14_geographic_expansion.py) | 9,922 review embeddings from 2,732 businesses across all 62 New York counties. The saved run uses seed 42. |
| 9 · Join socioeconomic outcomes | Joined county scores by FIPS to adult household income rank and four-year college completion estimates from the Opportunity Atlas. [Atlas analysis](scripts/15_opportunity_insights.py) | All 62 expansion counties matched both outcomes. College completion Pearson correlations were −0.504 (review-weighted) and −0.495 (business-equal); income rank correlations were −0.048 and −0.075. These are descriptive results for the saved sample. |

### What the score compares

An embedding is a numeric representation of text. MiniLM splits a review into tokens, produces a context-aware vector for each token, and pools the token vectors into one review vector. The two anchors are short reference descriptions embedded the same way.

For a county, we average its normalized review vectors, then compare the **county mean with the positive anchor** and the **county mean with the negative anchor** using cosine similarity. The score is the first cosine minus the second. A positive score means the county vector points more toward the positive description, relative to those two anchors. The same calculation works with a single review vector or a business mean. This is a text-based proxy whose content validity still needs human review.

### Run the analysis with existing inputs

The commands below assume the processed baseline files, cached checkpoints and photos, TIGER boundaries, and Opportunity Atlas ZIP are already available. Use an independent checkout to regenerate baseline artifacts.

- After preprocessing, run `09_county_crosswalk.py`, `04_embeddings.py`, and `10_third_place_scores.py` in that order. The historical MiniLM revision is `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Step 4 checks that the Step 3 embedding summary records this revision. Step 3 resolves the model's default revision, so confirm the revision or explicitly pin it in your reproduction checkout.
- Place the configuration, tokenizer, image processor, and `model.safetensors` from the [pinned CLIP checkpoint](https://huggingface.co/openai/clip-vit-base-patch32/tree/bf8895cff1da285aa497db31204d14464adcaa7c) in `data/raw/research_clip/`. Step 7 uses the image inventory and cached files from the image validation run.
- Save the [Opportunity Atlas county outcomes ZIP](https://www2.census.gov/ces/opportunity/county_outcomes.zip) as `data/raw/opportunity_atlas_county_outcomes.zip`.

```bash
python scripts/11_third_place_diagnostics.py --state New_York
python scripts/12_anchor_validation.py --state New_York --seed 42
python scripts/13_clip_embeddings.py --state New_York --smoke
python scripts/13_clip_embeddings.py --state New_York
python scripts/14_geographic_expansion.py --state New_York --seed 42
python scripts/15_opportunity_insights.py
```

Generated tables and figures are stored locally under `results/`. Step 8 refuses to overwrite a completed expansion. If the seed 42 run already exists, use its saved scores and proceed to Step 9. The statewide sample and its manifests live under `data/processed/expansion_New_York_36_42_45x4/`. The [annotation guidelines](docs/ANNOTATION_GUIDELINES.md) accompany the Step 6 worksheet.

### Research status

The project has produced and tested features for a future neighborhood typology. Clustering and cluster evaluation are still pending (`05_clustering.py` and `06_evaluate.py`). Human content validation is pending. The Atlas analysis pools different populations and time periods at county level, so the reported correlations cannot establish causality.

## Attribution

If using this dataset, cite the two papers specified by its authors on the source page (UCTopic, ACL 2022; Personalized Showcases, SIGIR 2023). Check dataset and image usage rights before redistribution.

### Score validation

[New York validation results](results/SCORE_VALIDATION.md) cover model-blinded review coding, anchor sensitivity, three statewide samples and Social Capital Atlas comparisons. Independent human validation remains open.
