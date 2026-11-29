# Research results summary

These results cover the saved New York experiments. The statewide analysis uses seed 42. The original NYC-area sample and the statewide sample have different sampling designs and are reported separately.

| Stage | Main result |
|---|---|
| Baseline coverage | 10,000 sampled businesses, 139,727 retained reviews, and eight matched counties. MiniLM encoded 138,898 reviews from 9,820 businesses with usable text into 384-dimensional vectors. |
| County scoring | Each county mean was compared with two reference descriptions. New York County's cosine difference was +0.02223 under review weighting. Hudson, NJ, had just two businesses and 26 reviews. |
| Aggregation diagnostics | In all seven counties outside Hudson, the middle half of business scores crossed zero. Equal business weighting preserved all eight county score signs, while some ranks changed. |
| Anchor robustness | County Spearman rank correlations with the original anchors were 0.905 for a close paraphrase, 0.833 for social behavior, and −0.238 for belonging. Each alternative preserved four of eight signs. The 68-review annotation worksheet awaits human labels. |
| CLIP pilot | Encoded 1,984 texts and 191 usable photos, including 168 paired reviews across seven counties. Image coverage was sparse and uneven. |
| Statewide expansion | Sampled 45 businesses per county and retained up to four usable text reviews per business. The saved run produced 9,922 review embeddings from 2,732 businesses with text across all 62 New York counties. |

## Opportunity Atlas

All 62 statewide counties joined by FIPS with both outcomes available. Each correlation uses one observation per county.

| Outcome | Pearson, review-weighted score | Pearson, business-equal score |
|---|---:|---:|
| Four-year college completion | −0.504 | −0.495 |
| Adult household income rank | −0.048 | −0.075 |

These are descriptive associations. The review score measures relative similarity to two reference sentences. Human content validation is pending, and the review and Atlas data represent different populations and time periods.

## Where to find the outputs

These paths are relative to the repository root. Generated tables, figures, and processed data are Git-ignored and available in the workspace that ran the experiments.

| Output | Local path |
|---|---|
| Baseline county scores | `results/tables/third_place_scores_New_York.csv` |
| Review and business distributions | `results/tables/third_place_review_summary_New_York.csv`, `results/tables/third_place_business_summary_New_York.csv` |
| County weighting and variance | `results/tables/third_place_county_weighting_New_York.csv`, `results/tables/third_place_variance_New_York.csv` |
| Anchor sensitivity and annotation worksheet | `results/tables/anchor_validation_New_York/` |
| CLIP coverage, scores, and rank comparisons | `results/tables/clip_New_York/` |
| Statewide coverage, scores, and embeddings | `data/processed/expansion_New_York_36_42_45x4/` |
| Atlas joins and correlation tables | `results/tables/opportunity_insights/` |
| Distribution, weighting, and Atlas plots | `results/figures/` |
