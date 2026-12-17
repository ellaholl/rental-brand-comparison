# Review sentiment analysis

Two tools that share one pipeline (`analyze.py`):

- `analyze.py` scores one set of reviews and reports sentiment by theme.
- `compare.py` compares several brands side by side, such as **Nuuly, BNTO and Rent the Runway**, and writes an
  interactive `dashboard.html`.

`data/sample_*.csv` is **synthetic example data written for testing** (brands are called Brand A, B and C).
It is not real reviews. The dashboard shows a warning banner whenever it sees synthetic data.

## Run
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python compare.py --input data/sample_compare.csv --out outputs   # open outputs/dashboard.html
pytest
```

## Compare Nuuly, BNTO and Rent the Runway
1. Copy `data/reviews_template.csv` to `data/rental_reviews.csv`.
2. Add one row per review with the same columns as the sample: `brand, source, date, rating, reviewer_type, label, text`. Only `brand` and `text` are required. `label` (your own positive, neutral or negative label) lets the tool check itself. Use the brand names `Nuuly`, `BNTO`,
   `Rent the Runway`.
3. Run `python compare.py --input data/rental_reviews.csv --out outputs`.

Aim for at least 30 reviews per brand. BNTO is a newer, smaller service with far fewer public reviews than the other
two, so expect wide intervals for it. The tool refuses to give a verdict for any brand under `--min-n` reviews
(default 30) and says so on the dashboard. Do not pad BNTO with reviews from other sources just to reach the number.
Collect the same kinds of sources for each brand, or note the difference.

## Metrics
Per brand: review count, mean sentiment with a 95% bootstrap interval, percent positive / neutral / negative,
net sentiment (positive minus negative), average star rating, and agreement between sentiment and stars.

Per theme (fit and sizing, condition and quality, delivery and returns, selection and style, pricing and value,
subscription, customer service, app and website): mean sentiment of the sentences that mention it, with the number
of mentions. Cells with fewer than 5 mentions are greyed out.

Per pair of brands: difference in mean sentiment with a bootstrap interval, a permutation-test p-value corrected
with the Holm method, and the Cliff's delta effect size.

## Weekly automatic update
`.github/workflows/update-dashboard.yml` runs every Monday (and on demand from the Actions tab):

1. Collects the latest App Store reviews for all three brands (Apple's public review feed, up to about 500 per app).
2. Collects Reddit posts too, but only if the repository has the secrets `REDDIT_CLIENT_ID`,
   `REDDIT_CLIENT_SECRET` and `REDDIT_USER_AGENT`. Without them this step is skipped.
3. Adds new reviews to `data/reviews.csv`. Duplicates are dropped and existing rows, including hand labels, are kept,
   so the dataset grows over time instead of being replaced.
4. If anything is new, reruns `compare.py` into `docs/` and commits. GitHub Pages serves `docs/`, so the live
   dashboard updates on its own. A week with no new reviews makes no commit.

To add reviews by hand, append rows to `data/reviews.csv` with the same columns and push; the next run includes them.

### Sources and Google Play
Every review today comes from the Apple App Store, and the dashboard says so. It also has a **Source** filter that
lists every source in the data, so new sources show up there automatically.

Google Play has no official way to read another company's reviews: its Reply to Reviews API only returns reviews of
apps you publish yourself, and the tools that pull other apps' reviews scrape the store. So Google Play is a
by-hand source:

1. Copy reviews from each app's Google Play page into a CSV with columns such as `date`, `rating` and `text`
   (no reviewer names).
2. Convert it to the project format, once per brand:
   `python collect_reviews.py csv --input play_nuuly.csv --brand Nuuly --source google-play --text-col text --rating-col rating --date-col date --out data/play_nuuly.csv`
3. Add it to the dataset and push:
   `python collect_reviews.py merge data/reviews.csv data/play_nuuly.csv --out data/reviews.csv`

The next weekly run rebuilds the dashboard with a Google Play option in the Source filter. Reddit appears the same way
once its API secrets are set.

## Collecting data responsibly
- Use reviews that are public and that you may use. Check each site's terms first. Many forbid scraping.
- Prefer manual collection, official exports or documented APIs, and cite each source.
- Keep only text, date, rating, source and brand. Do not store names or other personal details.
- Reviews are copyrighted by their authors. Publish aggregate results and short paraphrases, not full dumps.

## Known limits
Keyword theme tagging misses indirect wording. VADER can misread sarcasm. Reviews are self-selected and skew
negative. Different sites attract different customers, so a gap between brands may reflect where reviews were
collected. Validate against hand labels by adding a `label` column and running `analyze.py`.
