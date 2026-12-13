# Do player roles help predict football market value?

Individual capstone for **CS 3542 Data Mining & Visualization** (DAUST), by Fally SEYDI.

**Question:** does adding a K-Means "player role" to a model improve the prediction of a player's market-value bracket (Low, Medium, High, Elite)?

**Answer:** no. Player statistics and profile help a lot (+0.19 macro-F1), but the role cluster adds nothing (-0.0025, better in 0 of 5 seeds). The cluster is built from the same statistics the model already sees.

| Model | Features | Macro-F1 on the 2025 test season (mean of 5 seeds) |
|---|---|---|
| A | context only (age, height, foot, league, position) | 0.438 |
| B | A + performance statistics | 0.628 |
| C | B + K-Means role | 0.626 |

Model B is within one bracket of the true value 97.3% of the time. The hypothesis "C beats B" is **not supported**.

![Cluster profiles](docs/figures/cl2_cluster_profiles.png)

## Data
Public Transfermarkt dataset (players, appearances, player valuations), 2012-2025: 1.89 million appearances cleaned into 68,525 player-seasons for 19,321 players. `dataset.csv` lists the download links; `code.py` downloads the data itself. The raw data is not stored in this repository.

## Method
1. Clean and merge three tables into one row per player-season (at least 450 minutes).
2. Cluster players into 8 roles with K-Means (goals, assists, cards, minutes per game, position). The number of clusters follows a documented rule, because the silhouette score is low and flat.
3. Compare A, B and C with a tuned Random Forest, 5 seeds each, and paired tests. A Logistic Regression is a reference.
4. Train on seasons 2012-2024, test on 2025 (time-based split).

More figures: `docs/figures/`. Full write-up: [`docs/report.pdf`](docs/report.pdf). One-slide poster: `docs/Capstone_Poster.pptx`.

## Run it
```
pip install -r requirements.txt
python code.py
```
It downloads the data, cleans it, trains and evaluates everything, saves tables and figures to `project_output/`, prints a results summary and opens an interactive dashboard (Streamlit). Takes about 10 to 30 minutes.

Options: `--quick` (fast smoke test, numbers differ), `--data-dir DIR` (use local CSV files), `--no-dashboard`, `--skip-pipeline`.

## Limitations
One test season; no passing, defending, club or contract data; weak cluster structure (k = 8 comes from a stated rule); the data source is a live mirror, so a later download may differ slightly.

## AI disclosure
The code was written with the help of Claude (Anthropic) from my specifications and corrections; I ran it on the real data and checked the report against its output. The line ranges are listed at the top of `code.py` and in the report.
