#!/usr/bin/env python3
"""
CS 3542 capstone - Football market value: does a K-Means role cluster help predict the value bracket?
Fally SEYDI - Data Mining & Visualization - DAUST

AI DISCLOSURE (course AI usage policy)
    AI tool used: Claude (Anthropic), through claude.ai / Claude Code.
    HOW: Claude wrote the code below from specifications, decisions and corrections given by the student, then fixed it
    after the student ran it on his own computer and reported the output. WHERE (line numbers of this file):
      lines 42-237    settings, imports, package check, dataset.csv reader, dataset download   - generated with Claude
      lines 238-344   cleaning and the player-season table                                      - generated with Claude
      lines 345-670   clustering, A/B/C experiment, statistics, results summary                 - generated with Claude
      lines 671-834   report figures (matplotlib)                                               - generated with Claude
      lines 835-892   launcher and main()                                                       - generated with Claude
      lines 893-1436  interactive dashboard (Streamlit + Plotly)                                - generated with Claude
    Claude also helped write the report text and the presentation slides.
    WHAT THE STUDENT DID: chose the topic and dataset, wrote the research question, the hypothesis H1 and the design of
    the experiment (feature sets A, B, C; Random Forest; 5 seeds; K-Means roles) in the proposal and progress report,
    gave the professor's requirements, ran the code on the real dataset, and checked that the report matches its output.

HOW TO RUN (one command, nothing else to prepare)
        python code.py
    code.py does EVERYTHING, in this order:
        1. installs any missing package (pip)
        2. downloads the Transfermarkt dataset (the links are listed in dataset.csv; no account needed)
        3. cleans it and builds one row per player-season
        4. explores it (summary statistics)
        5. clusters the players into roles (K-Means) and checks the clusters (stability, Agglomerative, DBSCAN)
        6. runs the experiment: Random Forest on feature sets A, B and C, 5 seeds, tuning, paired tests
        7. saves the report figures, prints a RESULTS SUMMARY (the numbers quoted in report.pdf) and opens the
           interactive dashboard (Streamlit)
    Expected time: about 10-30 minutes depending on the computer (most of it is training the forests).
    Everything is written to the folder  project_output/  next to this file.

OPTIONS (all optional)
    --quick           smoke test (a few minutes). Its numbers are NOT the report's numbers.
    --data-dir DIR    use local players / appearances / player_valuations .csv or .csv.gz files instead of downloading
    --no-dashboard    run the analysis only, without opening the dashboard
    --skip-pipeline   reopen the dashboard on results already computed
The dashboard is not opened when the script runs without a terminal (for example inside an automated job).
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# ----------------------------------------------------------------------------------------------- settings
DATASET_CSV = "dataset.csv"   # lists where each table is downloaded from (columns: table,url,description)
DATA_BASES = [
    os.environ.get("TM_BASE", "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data"),  # official public mirror
]
KAGGLE_SLUG = "davidcariboo/player-scores"  # fallback source (kagglehub)
TABLES = ["players", "appearances", "player_valuations"]
LAST_SEASON = 2025          # the project's test season; later (still incomplete) seasons are ignored
MIN_MINUTES = 450
BRACKETS = ["Low", "Medium", "High", "Elite"]
SIL_TIE = 0.01   # silhouette differences below this are treated as a tie when choosing k (sampling noise alone is ~0.002)
BRACKET_QUANTILES = [0.40, 0.75, 0.95]   # thresholds computed on the TRAINING seasons only
POSITIONS = ["Attack", "Midfield", "Defender", "Goalkeeper"]
FEATS_A = ["goals_p90", "assists_p90", "yellows_p90", "reds_p90", "minutes", "games"]
FEATS_B_NUM = ["age", "height_in_cm"]
FEATS_B_CAT = ["position", "foot", "league"]
CL_FEATS = ["goals_p90", "assists_p90", "yellows_p90", "reds_p90", "minutes_per_game"]
TUNE_SPACE = {"clf__min_samples_leaf": [1, 3, 5, 10], "clf__max_features": ["sqrt", 0.3, 0.5],
              "clf__max_depth": [None, 20, 30]}
MODES = {  # tuning candidates, final trees, tuning trees, seeds
    "full": dict(tune=6, trees=300, tune_trees=100, seeds=[0, 1, 2, 3, 4]),   # the default: the report's settings
    "quick": dict(tune=2, trees=60, tune_trees=40, seeds=[0, 1]),             # smoke test only
}
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()


# ----------------------------------------------------------------------------------------------- environment
def _utf8_console():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def read_dataset_csv():
    """{table: url} from dataset.csv (next to this file). Missing or unreadable file -> {} (built-in links are used)."""
    import csv
    p = HERE / DATASET_CSV
    links = {}
    try:
        with open(p, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                t, u = (row.get("table") or "").strip(), (row.get("url") or "").strip()
                if t in TABLES and u:
                    links[t] = u
    except Exception:
        pass
    return links


def ensure_packages():
    """Install what is missing (pip), so the file runs on a fresh machine."""
    need = {"numpy": "numpy", "pandas": "pandas>=2.0", "sklearn": "scikit-learn", "scipy": "scipy",
            "plotly": "plotly>=5.20", "streamlit": "streamlit>=1.50", "matplotlib": "matplotlib"}
    todo = [pip for mod, pip in need.items() if importlib.util.find_spec(mod) is None]
    try:
        from importlib.metadata import version
        if importlib.util.find_spec("streamlit") and int(version("streamlit").split(".")[1]) < 50 \
                and int(version("streamlit").split(".")[0]) == 1:
            todo.append("streamlit>=1.50")
    except Exception:
        pass
    if todo:
        print(f"Installing missing packages: {', '.join(todo)} (one time) ...", flush=True)
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *todo])
        if r.returncode != 0:
            raise SystemExit("pip install failed. Install manually:  pip install numpy pandas scikit-learn scipy "
                             "plotly streamlit matplotlib")


def in_streamlit():
    """True when this file is being executed by `streamlit run` (dashboard mode)."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx(suppress_warning=True) is not None
    except Exception:
        return False


class Logger:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()

    def head(self, title):
        self("\n" + "=" * 74 + f"\n{title}\n" + "=" * 74)


# ----------------------------------------------------------------------------------------------- 1. data
def _download(url, dest, log, tries=3):
    import urllib.request
    tmp = dest.with_suffix(dest.suffix + ".part")
    for i in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (capstone CS3542)"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            tmp.replace(dest)
            return True
        except Exception as e:  # network error, 4xx/5xx...
            log(f"    attempt {i}/{tries} failed: {type(e).__name__}: {e}")
            time.sleep(2 * i)
    return False


def _kaggle_fallback(cache, log):
    log("  Primary source failed. Trying Kaggle (kagglehub) ...")
    if importlib.util.find_spec("kagglehub") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kagglehub"])
    import kagglehub
    folder = Path(kagglehub.dataset_download(KAGGLE_SLUG))
    for t in TABLES:
        src = folder / f"{t}.csv"
        if not src.exists():
            raise FileNotFoundError(f"{src} not found in the Kaggle dataset")
        (cache / f"{t}.csv").write_bytes(src.read_bytes())


def _local_file(folder, name):
    for ext in (".csv.gz", ".csv"):
        p = Path(folder) / f"{name}{ext}"
        if p.exists():
            return p
    return None


def load_tables(args, out, log):
    import pandas as pd
    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    links = read_dataset_csv()
    if links:
        log(f"  download links read from {DATASET_CSV}")
    data = {}
    for name in TABLES:
        path = _local_file(args.data_dir, name) if args.data_dir else (_local_file(cache, name) or _local_file(HERE, name))
        if path is None:
            ok = False
            urls = ([links[name]] if name in links else []) + [f"{b}/{name}.csv.gz" for b in DATA_BASES]
            for url in urls:
                log(f"  downloading {name} from {url} ...")
                ext = ".csv" if url.split("?")[0].endswith(".csv") else ".csv.gz"
                ok = _download(url, cache / f"{name}{ext}", log)
                if ok:
                    break
            if not ok:
                try:
                    _kaggle_fallback(cache, log)
                except Exception as e:
                    raise SystemExit(
                        f"\nCould not download '{name}'. Check the internet connection, or download the dataset from "
                        f"https://www.kaggle.com/datasets/{KAGGLE_SLUG} and run again with  --data-dir <folder>.\n"
                        f"Details: {e}")
            path = _local_file(cache, name)
        t0 = time.time()
        try:
            data[name] = pd.read_csv(path)
        except Exception:
            if args.data_dir:
                raise
            path.unlink(missing_ok=True)  # corrupt cache file: download again once
            _download(f"{DATA_BASES[0]}/{name}.csv.gz", cache / f"{name}.csv.gz", log)
            data[name] = pd.read_csv(cache / f"{name}.csv.gz")
        log(f"  {name:<18} rows={len(data[name]):>10,}  cols={data[name].shape[1]:>3}  ({time.time() - t0:.1f}s)  {path.name}")
    need = {"appearances": ["player_id", "date", "minutes_played", "goals", "assists", "yellow_cards", "red_cards"],
            "player_valuations": ["player_id", "date", "market_value_in_eur"],
            "players": ["player_id", "position", "foot", "height_in_cm", "date_of_birth"]}
    for t, cols in need.items():
        miss = [c for c in cols if c not in data[t].columns]
        if miss:
            raise SystemExit(f"Table '{t}' lacks the columns {miss}; the dataset format changed.")
    src_files = [_local_file(args.data_dir, t) if args.data_dir else (_local_file(cache, t) or _local_file(HERE, t))
                 for t in TABLES]
    stamp = max(os.path.getmtime(p) for p in src_files if p is not None)
    return data, time.strftime("%Y-%m-%d", time.localtime(stamp))


# ----------------------------------------------------------------------------------------------- 2. cleaning
def build_modeling_table(data, log):
    import numpy as np
    import pandas as pd
    steps = []

    def step(name, before, after, note=""):
        steps.append({"step": name, "rows_before": before, "rows_after": after, "removed": before - after, "note": note})
        log(f"  {name:<58} {before:>10,} -> {after:>10,}  ({before - after:,} removed) {note}")

    def season_of(d):  # a season starts in July: Aug 2023 -> 2023, Mar 2024 -> 2023
        return d.dt.year - (d.dt.month < 7).astype(int)

    app = data["appearances"].copy()
    raw_n = len(app)
    stat_cols = ["minutes_played", "goals", "assists", "yellow_cards", "red_cards"]
    keep = ["player_id", "date", "competition_id"] + stat_cols if "competition_id" in app else ["player_id", "date"] + stat_cols
    app = app[keep]
    n = len(app)
    app = app.drop_duplicates()
    step("appearances: exact duplicate rows", n, len(app))
    n = len(app)
    app["date"] = pd.to_datetime(app["date"], errors="coerce")
    app = app.dropna(subset=["date", "player_id"])
    step("appearances: missing date or player_id", n, len(app))
    miss_stat = int(app[stat_cols].isna().any(axis=1).sum())
    for c in stat_cols:
        app[c] = pd.to_numeric(app[c], errors="coerce").fillna(0)
    log(f"  (info) appearances with a missing stat value, set to 0: {miss_stat}")
    log(f"  (info) appearances above 120 minutes: {int((app.minutes_played > 120).sum())} | with 5+ goals in a game: "
        f"{int((app.goals >= 5).sum())} (kept, flagged)")
    n = len(app)
    app = app[app["minutes_played"] > 0]
    step("appearances: zero-minute appearances", n, len(app))
    app["season"] = season_of(app["date"])
    n = len(app)
    app = app[app["season"] <= LAST_SEASON]
    step(f"appearances: after season {LAST_SEASON} (incomplete, ignored)", n, len(app))

    if "competition_id" in app:  # league = the competition where the player spent most minutes that season
        lg = (app.groupby(["player_id", "season", "competition_id"], as_index=False)["minutes_played"].sum()
              .sort_values(["player_id", "season", "minutes_played"], ascending=[True, True, False])
              .drop_duplicates(["player_id", "season"])[["player_id", "season", "competition_id"]]
              .rename(columns={"competition_id": "league"}))
    else:
        lg = None
    agg = (app.groupby(["player_id", "season"])
           .agg(minutes=("minutes_played", "sum"), games=("date", "count"), goals=("goals", "sum"),
                assists=("assists", "sum"), yellows=("yellow_cards", "sum"), reds=("red_cards", "sum"))
           .reset_index())
    step("appearances -> player-season rows", len(app), len(agg), "(aggregation)")
    n = len(agg)
    agg = agg[agg["minutes"] >= MIN_MINUTES].copy()
    step(f"player-seasons below {MIN_MINUTES} minutes", n, len(agg))
    for c in ["goals", "assists", "yellows", "reds"]:
        agg[f"{c}_p90"] = agg[c] * 90.0 / agg["minutes"]
    agg["minutes_per_game"] = agg["minutes"] / agg["games"]
    agg = agg.merge(lg, on=["player_id", "season"], how="left") if lg is not None else agg.assign(league=np.nan)

    val = data["player_valuations"][["player_id", "date", "market_value_in_eur"]].copy()
    n = len(val)
    val["date"] = pd.to_datetime(val["date"], errors="coerce")
    val = val.dropna(subset=["date", "market_value_in_eur"])
    step("valuations: missing date or value", n, len(val))
    n = len(val)
    val = val[val["market_value_in_eur"] > 0]
    step("valuations: value <= 0", n, len(val))
    val["season"] = season_of(val["date"])
    n = len(val)
    val = (val.sort_values("date").groupby(["player_id", "season"], as_index=False).last()
           [["player_id", "season", "market_value_in_eur"]].rename(columns={"market_value_in_eur": "value_eur"}))
    step("valuations: keep the latest per player-season", n, len(val))

    pl = data["players"].copy()
    pl["date_of_birth"] = pd.to_datetime(pl["date_of_birth"], errors="coerce")
    club = "current_club_name" if "current_club_name" in pl else None
    ctry = "country_of_citizenship" if "country_of_citizenship" in pl else None
    pl["current_club"] = pl[club] if club else np.nan
    pl["country"] = pl[ctry] if ctry else np.nan
    pl = pl[["player_id", "name", "position", "foot", "height_in_cm", "date_of_birth", "current_club", "country"]]

    n = len(agg)
    m = agg.merge(val, on=["player_id", "season"], how="inner")
    step("player-seasons with a valuation", n, len(m))
    m = m.merge(pl, on="player_id", how="left")
    m["age"] = (pd.to_datetime(m["season"].astype(str) + "-12-31") - m["date_of_birth"]).dt.days / 365.25
    bad_h = int(((m["height_in_cm"] < 140) | (m["height_in_cm"] > 215)).sum())
    bad_a = int(((m["age"] < 15) | (m["age"] > 45)).sum())
    m.loc[(m["height_in_cm"] < 140) | (m["height_in_cm"] > 215), "height_in_cm"] = np.nan
    m.loc[(m["age"] < 15) | (m["age"] > 45), "age"] = np.nan
    log(f"  (info) implausible heights set to missing (<140 or >215 cm): {bad_h} | implausible ages (<15 or >45): {bad_a}")

    for c in ["position", "foot"]:  # the dataset writes some gaps as the word "Missing"
        m[c] = m[c].where(~m[c].isin(["Missing", "missing", ""]))
    cols = ["position", "foot", "league", "height_in_cm", "age"]
    miss = (m[cols].isna().mean() * 100).round(2).rename("pct_missing").to_frame()
    log("\n  Missing values in the modeling table (% of rows), before filling:")
    log(miss.to_string())
    for c in ["position", "foot", "league"]:  # categorical gaps become their own level; numeric gaps are imputed in the models
        m[c] = m[c].fillna("Unknown").astype(str)
    m["name"] = m["name"].fillna("Player " + m["player_id"].astype(str))
    m = m.drop(columns=["date_of_birth"]).sort_values(["player_id", "season"]).reset_index(drop=True)
    log(f"\n  MODELING TABLE: {len(m):,} player-seasons, {m['player_id'].nunique():,} players, "
        f"seasons {int(m.season.min())}-{int(m.season.max())}")
    return m, pd.DataFrame(steps), miss, raw_n


# ----------------------------------------------------------------------------------------------- 3. analysis
def run_pipeline(args, out):
    import numpy as np
    import pandas as pd
    from scipy import stats
    from sklearn.cluster import KMeans
    from sklearn.compose import ColumnTransformer
    from sklearn.decomposition import PCA
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score, silhouette_score
    from sklearn.model_selection import GroupKFold, RandomizedSearchCV
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    t_start = time.time()
    out.mkdir(parents=True, exist_ok=True)
    cfg = MODES[args.mode]
    log = Logger(out / "run_log.txt")
    log(f"mode = {args.mode} | tuning candidates = {cfg['tune']} | final trees = {cfg['trees']} | seeds = {cfg['seeds']}")
    if args.mode == "quick":
        log("QUICK MODE: smoke test only. The numbers below are not reliable.")

    # ---- 1 load
    log.head("1. LOAD THE DATASET")
    data, downloaded = load_tables(args, out, log)

    # ---- 2 clean
    log.head("2. CLEANING LOG")
    model, clog, miss, raw_n = build_modeling_table(data, log)
    clog.to_csv(out / "cleaning_log.csv", index=False)
    miss.to_csv(out / "missing_values.csv")
    del data

    seasons = model["season"].value_counts().sort_index()
    if LAST_SEASON not in seasons.index or seasons[LAST_SEASON] < 1000:
        raise SystemExit(f"Season {LAST_SEASON} has too few rows ({seasons.get(LAST_SEASON, 0)}) to be the test season.")
    train_mask = model["season"] < LAST_SEASON
    edges = model.loc[train_mask, "value_eur"].quantile(BRACKET_QUANTILES).values
    model["bracket"] = np.digitize(model["value_eur"], edges)
    model["split"] = np.where(train_mask, "train", "test")
    tr, te = model[train_mask], model[~train_mask]
    log(f"\n  Split: train seasons {int(tr.season.min())}-{int(tr.season.max())} ({len(tr):,} rows) | "
        f"test season {LAST_SEASON} ({len(te):,} rows)")
    log("  Bracket edges from the training seasons (EUR): " + ", ".join(f"{e:,.0f}" for e in edges))
    share = pd.DataFrame({"train": tr["bracket"].value_counts(normalize=True).sort_index() * 100,
                          "test": te["bracket"].value_counts(normalize=True).sort_index() * 100})
    share.index = BRACKETS
    share.to_csv(out / "bracket_share_train_vs_test.csv")
    log("  Bracket share, train vs test (%):\n" + share.round(1).to_string())

    # ---- 3 EDA
    log.head("3. EXPLORATORY DATA ANALYSIS")
    v = model["value_eur"]
    log(f"  Market value: median EUR {v.median():,.0f} | mean EUR {v.mean():,.0f} | max EUR {v.max():,.0f}")
    log(f"  Skewness raw {v.skew():.2f} -> after log10 {np.log10(v).skew():.2f}")
    q1, q3 = v.quantile([0.25, 0.75])
    log(f"  Values above Q3 + 1.5 IQR: {(v > q3 + 1.5 * (q3 - q1)).sum():,} ({(v > q3 + 1.5 * (q3 - q1)).mean() * 100:.1f}%)"
        " - real stars, kept")
    log("  Median value by position (EUR):\n" + model.groupby("position")["value_eur"].median().to_string())
    num = model[FEATS_A + ["minutes_per_game", "age", "height_in_cm"]].assign(log_value=np.log10(v))
    corr = num.corr()["log_value"].drop("log_value").sort_values(ascending=False)
    corr.rename("corr_with_log10_value").to_csv(out / "eda_correlation.csv")
    log("  Correlation of each feature with log10 value:\n" + corr.round(2).to_string())

    # ---- 4 clustering
    log.head("4. CLUSTERING (K-MEANS PLAYER-ROLE PROFILES)")
    cl_prep = ColumnTransformer([("num", StandardScaler(), CL_FEATS),
                                 ("pos", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["position"])])
    X_tr = cl_prep.fit_transform(tr)
    X_all = cl_prep.transform(model)
    rows = []
    for k in range(3, 11):
        km = KMeans(n_clusters=k, n_init=5, random_state=0).fit(X_tr)
        sils = [silhouette_score(X_tr, km.labels_, sample_size=10000, random_state=r) for r in range(3)]
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": float(np.mean(sils)), "silhouette_std": float(np.std(sils))})
        log(f"  k={k:>2}  inertia={km.inertia_:>10,.0f}  silhouette={np.mean(sils):.3f} (+/- {np.std(sils):.3f} over 3 samples)")
    ksel = pd.DataFrame(rows)
    ksel.to_csv(out / "k_selection.csv", index=False)
    cand = ksel[ksel["k"].between(4, 8)]
    best_sil = cand["silhouette"].max()
    K = int(cand.loc[cand["silhouette"] >= best_sil - SIL_TIE, "k"].max())
    log(f"  Silhouette is almost flat. Rule: among k = 4..8, take the largest k whose silhouette is within {SIL_TIE} "
        f"of the best ({best_sil:.3f})  ->  k = {K}")
    km = KMeans(n_clusters=K, n_init=10, random_state=0).fit(X_tr)
    model["cluster"] = km.predict(X_all)
    pca = PCA(n_components=2, random_state=0).fit(X_tr)
    pcs = pca.transform(X_all)
    model["pc1"], model["pc2"] = pcs[:, 0], pcs[:, 1]
    tr = model[train_mask]
    summ = tr.groupby("cluster").agg(
        size=("player_id", "size"), top_position=("position", lambda s: s.value_counts().index[0]),
        top_position_share_pct=("position", lambda s: s.value_counts(normalize=True).iloc[0] * 100),
        mean_goals_p90=("goals_p90", "mean"), mean_assists_p90=("assists_p90", "mean"),
        mean_yellows_p90=("yellows_p90", "mean"), mean_reds_p90=("reds_p90", "mean"),
        mean_minutes_per_game=("minutes_per_game", "mean"), mean_age=("age", "mean"),
        median_value_eur=("value_eur", "median")).round(3).reset_index()
    summ.insert(2, "share_pct", (summ["size"] / len(tr) * 100).round(1))
    summ.to_csv(out / "cluster_summary.csv", index=False)
    log("\n  Cluster summary (training seasons):\n" + summ.to_string(index=False))

    # sanity checks promised in the proposal: stability across seeds, and other algorithms on a sample
    from sklearn.cluster import DBSCAN, AgglomerativeClustering
    from sklearn.metrics import adjusted_rand_score
    from sklearn.neighbors import NearestNeighbors
    labs = [KMeans(n_clusters=K, n_init=3, random_state=r).fit_predict(X_tr) for r in range(5)]
    aris = [adjusted_rand_score(labs[i], labs[j]) for i in range(5) for j in range(i + 1, 5)]
    rng = np.random.default_rng(0)
    idx = rng.choice(len(X_tr), size=min(6000, len(X_tr)), replace=False)
    Xs, ref = X_tr[idx], km.predict(X_tr[idx])
    agg_lab = AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(Xs)
    kd = NearestNeighbors(n_neighbors=10).fit(Xs).kneighbors(Xs)[0][:, -1]
    eps = float(np.quantile(kd, 0.90))
    db_lab = DBSCAN(eps=eps, min_samples=10).fit_predict(Xs)
    db_k = len(set(db_lab) - {-1})
    ok = db_lab != -1
    sanity = pd.DataFrame([
        {"check": f"K-Means stability: mean ARI between 5 seeds (k={K})", "value": float(np.mean(aris))},
        {"check": f"Agglomerative (Ward, k={K}) vs K-Means: ARI on a 6,000-row sample", "value": adjusted_rand_score(ref, agg_lab)},
        {"check": f"DBSCAN (eps={eps:.2f}, min_samples=10): clusters found", "value": db_k},
        {"check": "DBSCAN: share of points labelled noise", "value": float((~ok).mean())},
        {"check": "DBSCAN vs K-Means: ARI on non-noise points",
         "value": adjusted_rand_score(ref[ok], db_lab[ok]) if db_k > 1 else float("nan")}])
    sanity.to_csv(out / "cluster_sanity_checks.csv", index=False)
    log("\n  Cluster sanity checks:\n" + sanity.round(3).to_string(index=False))

    # ---- 5 experiment
    log.head("5. EXPERIMENT: A / B / C FEATURE SETS (RANDOM FOREST)")
    model["cluster"] = model["cluster"].astype(str)
    tr, te = model[train_mask], model[~train_mask]
    SETS = {"A": (FEATS_A, []), "B": (FEATS_A + FEATS_B_NUM, FEATS_B_CAT),
            "C": (FEATS_A + FEATS_B_NUM, FEATS_B_CAT + ["cluster"])}
    y_tr, y_te = tr["bracket"].values, te["bracket"].values

    def make_pipe(cond, seed, trees, params=None):
        numc, catc = SETS[cond]
        parts = [("num", SimpleImputer(strategy="median"), numc)]
        if catc:
            parts.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), catc))
        rf = RandomForestClassifier(n_estimators=trees, class_weight="balanced", n_jobs=-1, random_state=seed,
                                    **(params or {}))
        return Pipeline([("prep", ColumnTransformer(parts)), ("clf", rf)])

    best, tune_rows = {}, []
    for cond in "ABC":
        t0 = time.time()
        cols = SETS[cond][0] + SETS[cond][1]
        gs = RandomizedSearchCV(make_pipe(cond, 0, cfg["tune_trees"]), TUNE_SPACE, n_iter=cfg["tune"],
                                scoring="f1_macro", cv=GroupKFold(n_splits=3), random_state=0, n_jobs=1, refit=False)
        gs.fit(tr[cols], y_tr, groups=tr["player_id"])
        bp = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
        best[cond] = bp
        tune_rows.append({"condition": cond, "best_cv_macro_f1": round(gs.best_score_, 4), **bp})
        log(f"  tuning {cond}: best CV macro-F1 {gs.best_score_:.3f} with {bp} ({time.time() - t0:.0f}s)")
    pd.DataFrame(tune_rows).to_csv(out / "tuning_results.csv", index=False)
    (out / "best_params.json").write_text(json.dumps(best, indent=2))

    runs, models0 = [], {}
    for seed in cfg["seeds"]:
        for cond in "ABC":
            cols = SETS[cond][0] + SETS[cond][1]
            t0 = time.time()
            pipe = make_pipe(cond, seed, cfg["trees"], best[cond]).fit(tr[cols], y_tr)
            fit_s = time.time() - t0
            pred = pipe.predict(te[cols])
            rec = recall_score(y_te, pred, labels=[0, 1, 2, 3], average=None, zero_division=0)
            row = {"condition": cond, "seed": seed, "macro_f1": f1_score(y_te, pred, average="macro"),
                   "accuracy": accuracy_score(y_te, pred), "fit_s": fit_s,
                   **{f"recall_{b}": r for b, r in zip(BRACKETS, rec)}}
            for pos in POSITIONS:
                mk = (te["position"] == pos).values
                row[f"f1_{pos}"] = f1_score(y_te[mk], pred[mk], average="macro") if mk.any() else np.nan
            runs.append(row)
            log(f"  seed {seed} | {cond} | macro-F1 {row['macro_f1']:.4f} | acc {row['accuracy']:.4f} | fit {fit_s:.0f}s")
            if seed == cfg["seeds"][0]:
                models0[cond] = (pipe, pred)

    # logistic regression reference on B
    numc, catc = SETS["B"]
    lr = Pipeline([("prep", ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), numc),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), catc)])),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))])
    t0 = time.time()
    lr.fit(tr[numc + catc], y_tr)
    p = lr.predict(te[numc + catc])
    rec = recall_score(y_te, p, labels=[0, 1, 2, 3], average=None, zero_division=0)
    lr_row = {"condition": "LogReg(B)", "seed": 0, "macro_f1": f1_score(y_te, p, average="macro"),
              "accuracy": accuracy_score(y_te, p), "fit_s": time.time() - t0,
              **{f"recall_{b}": r for b, r in zip(BRACKETS, rec)}}
    for pos in POSITIONS:
        mk = (te["position"] == pos).values
        lr_row[f"f1_{pos}"] = f1_score(y_te[mk], p[mk], average="macro") if mk.any() else np.nan
    runs.append(lr_row)
    log(f"  LogReg on B features | macro-F1 {lr_row['macro_f1']:.4f} | acc {lr_row['accuracy']:.4f}")

    R = pd.DataFrame(runs)
    R.to_csv(out / "experiment_runs.csv", index=False)
    rf_runs = R[R["condition"].isin(list("ABC"))]
    summary = rf_runs.groupby("condition").agg(
        macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"), acc_mean=("accuracy", "mean"),
        acc_std=("accuracy", "std"), elite_recall_mean=("recall_Elite", "mean"), fit_s_mean=("fit_s", "mean")).round(4)
    summary.to_csv(out / "experiment_summary.csv")
    log("\n  SUMMARY (mean and std over seeds):\n" + summary.to_string())
    posf1 = rf_runs.groupby("condition")[[f"f1_{p}" for p in POSITIONS]].mean().round(4)
    posf1.to_csv(out / "per_position_f1.csv")

    piv = rf_runs.pivot(index="seed", columns="condition", values="macro_f1")
    paired = pd.DataFrame({"seed": piv.index, "B_minus_A": (piv["B"] - piv["A"]).values,
                           "C_minus_B": (piv["C"] - piv["B"]).values})
    paired.to_csv(out / "paired_differences.csv", index=False)
    cb, ba = paired["C_minus_B"], paired["B_minus_A"]
    p_ba = stats.ttest_rel(piv["B"], piv["A"]).pvalue
    p_cb = stats.ttest_rel(piv["C"], piv["B"]).pvalue
    thr = summary.loc["B", "macro_f1_std"]
    h1 = bool(cb.mean() > 0 and cb.mean() > thr)
    pd.DataFrame([{"comparison": "B - A", "mean": ba.mean(), "std": ba.std(), "seeds_positive": int((ba > 0).sum()),
                   "n_seeds": len(ba), "p_value": p_ba},
                  {"comparison": "C - B", "mean": cb.mean(), "std": cb.std(), "seeds_positive": int((cb > 0).sum()),
                   "n_seeds": len(ba), "p_value": p_cb}]).to_csv(out / "paired_tests.csv", index=False)
    log("\n  PAIRED DIFFERENCES IN MACRO-F1 (per seed):")
    log(f"  B - A : mean {ba.mean():+.4f} | std {ba.std():.4f} | seeds positive {(ba > 0).sum()}/{len(ba)} | paired t-test p = {p_ba:.4f}")
    log(f"  C - B : mean {cb.mean():+.4f} | std {cb.std():.4f} | seeds positive {(cb > 0).sum()}/{len(cb)} | paired t-test p = {p_cb:.4f}")
    log(f"  H1 rule (mean C-B > 0 AND > std of B's macro-F1 = {thr:.4f}):  {'SUPPORTED' if h1 else 'NOT SUPPORTED'}")
    d_pos = rf_runs.pivot(index="seed", columns="condition", values=[f"f1_{p}" for p in POSITIONS])
    gain = pd.DataFrame({p: {"mean_C_minus_B": (d_pos[(f"f1_{p}", "C")] - d_pos[(f"f1_{p}", "B")]).mean(),
                             "std": (d_pos[(f"f1_{p}", "C")] - d_pos[(f"f1_{p}", "B")]).std()} for p in POSITIONS}).T.round(4)
    gain.to_csv(out / "per_position_gain_C_minus_B.csv")
    log("\n  C - B macro-F1 by position:\n" + gain.to_string())

    # robustness: brackets defined inside each season (removes the effect of value inflation)
    rel = model.groupby("season")["value_eur"].rank(pct=True)
    model["bracket_rel"] = np.digitize(rel, BRACKET_QUANTILES)
    rob = []
    for cond in "ABC":
        cols = SETS[cond][0] + SETS[cond][1]
        pipe = make_pipe(cond, 0, cfg["trees"], best[cond]).fit(model.loc[train_mask, cols], model.loc[train_mask, "bracket_rel"])
        pr = pipe.predict(model.loc[~train_mask, cols])
        yt = model.loc[~train_mask, "bracket_rel"]
        rob.append({"condition": cond, "macro_f1": round(f1_score(yt, pr, average="macro"), 4),
                    "accuracy": round(accuracy_score(yt, pr), 4)})
    pd.DataFrame(rob).to_csv(out / "robustness_season_relative.csv", index=False)
    log("\n  Robustness (season-relative brackets, seed 0):\n" + pd.DataFrame(rob).to_string(index=False))

    # confusion matrices and feature importance of the seed-0 models
    for cond in "BC":
        cm = confusion_matrix(y_te, models0[cond][1], labels=[0, 1, 2, 3], normalize="true")
        pd.DataFrame(cm, index=BRACKETS, columns=BRACKETS).round(4).to_csv(out / f"confusion_{cond}.csv")
    pipeC = models0["C"][0]
    names = pipeC.named_steps["prep"].get_feature_names_out()
    imp = pipeC.named_steps["clf"].feature_importances_
    groups = SETS["C"][0] + SETS["C"][1]
    owner = []
    for nme in names:
        raw = nme.split("__", 1)[1]
        owner.append(next((g for g in sorted(groups, key=len, reverse=True) if raw == g or raw.startswith(g + "_")), raw))
    fi = pd.DataFrame({"feature": owner, "importance": imp}).groupby("feature", as_index=False)["importance"].sum()
    fi = fi.sort_values("importance", ascending=False)
    fi.to_csv(out / "feature_importance_C.csv", index=False)
    log(f"\n  Importance of the cluster feature in C: {fi.loc[fi.feature == 'cluster', 'importance'].sum() * 100:.1f}%")

    # ---- 6 dashboard data
    log.head("6. PREPARING THE DASHBOARD DATA")
    dash = model.copy()
    dash["cluster"] = dash["cluster"].astype(int)
    for cond, tag in (("B", "pB"), ("C", "pC")):
        pipe, pred = models0[cond]
        cols = SETS[cond][0] + SETS[cond][1]
        proba = pipe.predict_proba(te[cols])
        dash.loc[te.index, f"pred_{cond}"] = pred
        for i, b in enumerate(BRACKETS):
            dash.loc[te.index, f"{tag}_{b}"] = proba[:, list(pipe.classes_).index(i)] if i in pipe.classes_ else 0.0
    keep = ["player_id", "name", "season", "split", "position", "league", "foot", "age", "height_in_cm", "current_club",
            "country", "games", "minutes", "goals", "assists", "yellows", "reds", "goals_p90", "assists_p90",
            "yellows_p90", "reds_p90", "minutes_per_game", "value_eur", "bracket", "cluster", "pc1", "pc2", "pred_B",
            "pred_C"] + [f"p{m}_{b}" for m in "BC" for b in BRACKETS]
    dash[keep].round(4).to_csv(out / "dashboard_data.csv.gz", index=False)

    info = {"modeling_rows": int(len(model)), "players": int(model["player_id"].nunique()), "appearances_raw": int(raw_n),
            "train_rows": int(len(tr)), "test_rows": int(len(te)), "test_season": LAST_SEASON,
            "train_seasons": [int(tr.season.min()), int(tr.season.max())], "k": K,
            "bracket_edges_eur": [float(e) for e in edges], "mode": args.mode, "tune_candidates": cfg["tune"],
            "final_trees": cfg["trees"], "seeds": cfg["seeds"], "h1_supported": h1, "data_downloaded": downloaded,
            "runtime_min": round((time.time() - t_start) / 60, 1)}
    (out / "run_info.json").write_text(json.dumps(info, indent=2))
    log.head("7. FIGURES FOR THE REPORT (matplotlib)")
    try:
        make_figures(out, log)
    except Exception as e:  # a plotting problem must never stop the analysis
        log(f"  (figures skipped: {type(e).__name__}: {e})")
    pB = models0["B"][1]
    exact_B = float((pB == y_te).mean())
    within1_B = float((np.abs(pB.astype(int) - y_te) <= 1).mean())
    lines = [
        "RESULTS SUMMARY (the numbers quoted in report.pdf)",
        f"  Dataset            : {info['appearances_raw']:,} raw appearances -> {info['modeling_rows']:,} player-seasons, "
        f"{info['players']:,} players",
        f"  Split              : train {info['train_seasons'][0]}-{info['train_seasons'][1]} = {info['train_rows']:,} rows | "
        f"test {LAST_SEASON} = {info['test_rows']:,} rows",
        "  Bracket edges (EUR): " + " / ".join(f"{e:,.0f}" for e in edges),
        f"  K-Means            : k = {K} (silhouette {float(ksel.loc[ksel.k == K, 'silhouette'].iloc[0]):.3f})",
        f"  Settings           : {cfg['tune']} tuning candidates, {cfg['trees']} trees, seeds {cfg['seeds']}",
        "  Macro-F1 on the test season (mean +/- std over seeds):",
        *[f"    {c}: {summary.loc[c, 'macro_f1_mean']:.4f} +/- {summary.loc[c, 'macro_f1_std']:.4f}   "
          f"(accuracy {summary.loc[c, 'acc_mean']:.4f})" for c in "ABC"],
        f"    Logistic regression on B: {lr_row['macro_f1']:.4f}",
        f"  B - A = {ba.mean():+.4f} (positive in {int((ba > 0).sum())}/{len(ba)} seeds, p = {p_ba:.4f})",
        f"  C - B = {cb.mean():+.4f} (positive in {int((cb > 0).sum())}/{len(cb)} seeds, p = {p_cb:.4f})",
        f"  H1 (mean C-B > 0 and > std of B = {thr:.4f}): {'SUPPORTED' if h1 else 'NOT SUPPORTED'}",
        f"  Model B exact bracket accuracy {exact_B * 100:.1f}% | within one bracket {within1_B * 100:.1f}%",
        f"  Season-relative robustness (macro-F1): " + " | ".join(f"{r['condition']} {r['macro_f1']:.3f}" for r in rob),
        f"  Cluster feature share of importance in C: {fi.loc[fi.feature == 'cluster', 'importance'].sum() * 100:.1f}%",
        f"  Run time: {info['runtime_min']} min",
    ]
    log.head("\n".join(lines).split("\n")[0])
    for ln in lines[1:]:
        log(ln)
    (out / "results_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    info["exact_acc_B"], info["within_one_B"] = round(exact_B, 4), round(within1_B, 4)
    (out / "run_info.json").write_text(json.dumps(info, indent=2))
    log(f"\n  Done. Results are in: {out}")
    return info



# ----------------------------------------------------------------------------------------------- figures (matplotlib)
def make_figures(out, log):
    """Static figures for the report, written to project_output/figures/ from the result files."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    d = pd.read_csv(out / "dashboard_data.csv.gz")
    info = json.loads((out / "run_info.json").read_text())
    ksel, corr = pd.read_csv(out / "k_selection.csv"), pd.read_csv(out / "eda_correlation.csv", index_col=0).iloc[:, 0]
    runs, summ = pd.read_csv(out / "experiment_runs.csv"), pd.read_csv(out / "experiment_summary.csv", index_col=0)
    paired, fi = pd.read_csv(out / "paired_differences.csv"), pd.read_csv(out / "feature_importance_C.csv")
    edges, K = info["bracket_edges_eur"], info["k"]
    col = {"A": "#8E9AAF", "B": "#3D7EA6", "C": "#E69F00"}
    ink = "#1a1a1a"

    def eur(v):
        return f"€{v / 1e6:g}M" if v >= 1e6 else f"€{v / 1e3:g}K"

    def finish(fig, name):
        fig.tight_layout()
        fig.savefig(fig_dir / name, dpi=160)
        plt.close(fig)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#888888", "axes.titleweight": "bold"})
    ticks = [1e5, 3e5, 1e6, 3e6, 1e7, 3e7, 1e8]

    # EDA 1: value distribution
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.hist(np.log10(d["value_eur"]), bins=60, color="#257de0", edgecolor="white", linewidth=0.6)
    for e in edges:
        ax.axvline(np.log10(e), color="#666666", ls="--", lw=1)
    ax.set_xticks(np.log10(ticks))
    ax.set_xticklabels([eur(t) for t in ticks])
    ax.set_xlabel("Market value (log scale); dashed lines = bracket edges")
    ax.set_ylabel("Player-seasons")
    ax.set_title("Values are right-skewed: most players are cheap")
    finish(fig, "eda1_value_distribution.png")

    # EDA 2: value by position
    order = [p for p in ["Attack", "Midfield", "Defender", "Goalkeeper"] if p in set(d["position"])]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bp = ax.boxplot([d.loc[d["position"] == p, "value_eur"] for p in order], tick_labels=order, patch_artist=True,
                    flierprops=dict(marker=".", markersize=2, alpha=0.3), medianprops=dict(color=ink))
    for patch, c in zip(bp["boxes"], ["#257de0", "#f47230", "#00b894", "#f2a600"]):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
    ax.set_yscale("log")
    ax.set_yticks(ticks)
    ax.set_yticklabels([eur(t) for t in ticks])
    ax.minorticks_off()
    ax.set_title("Market value by position")
    finish(fig, "eda2_value_by_position.png")

    # EDA 3: correlation with log value
    c = corr.sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(c.index, c.values, color=["#3D7EA6" if v >= 0 else "#E69F00" for v in c.values])
    ax.axvline(0, color="#888888", lw=0.8)
    ax.set_xlabel("Correlation with log10 market value")
    ax.set_title("Which numbers move with value")
    finish(fig, "eda3_correlation.png")

    # Clustering 1: elbow + silhouette (two panels, one axis each)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.5))
    a1.plot(ksel["k"], ksel["inertia"], marker="o", color="#3D7EA6")
    a1.set_title("Elbow: inertia")
    a1.set_xlabel("k")
    a2.errorbar(ksel["k"], ksel["silhouette"], yerr=ksel.get("silhouette_std"), marker="o", color="#E69F00", capsize=3)
    a2.axvline(K, color="#666666", ls="--", lw=1)
    a2.set_title(f"Silhouette (chosen k = {K})")
    a2.set_xlabel("k")
    finish(fig, "cl1_k_selection.png")

    # Clustering 2: profile heatmap (z-scores vs all training rows)
    tr = d[d["split"] == "train"].copy()
    tr["log_value"] = np.log10(tr["value_eur"])
    feats = ["goals_p90", "assists_p90", "yellows_p90", "reds_p90", "minutes_per_game", "age", "log_value"]
    z = (tr.groupby("cluster")[feats].mean() - tr[feats].mean()) / tr[feats].std()
    labels = []
    for k in z.index:
        vc = tr.loc[tr["cluster"] == k, "position"].value_counts(normalize=True)
        labels.append(f"C{k} · {vc.index[0]} {vc.iloc[0]:.0%}")
    fig, ax = plt.subplots(figsize=(9.5, 0.55 * len(z) + 1.6))
    im = ax.imshow(z.values, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(len(feats)))
    ax.set_xticklabels(["Goals/90", "Assists/90", "Yellows/90", "Reds/90", "Min/game", "Age", "log10 value"])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(z)))
    ax.set_yticklabels(labels)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            ax.text(j, i, f"{z.values[i, j]:.1f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(z.values[i, j]) > 1.2 else ink)
    fig.colorbar(im, ax=ax, label="z-score vs all training rows", shrink=0.8)
    ax.spines[:].set_visible(False)
    finish(fig, "cl2_cluster_profiles.png")

    # Experiment 1: macro-F1 by condition
    rf = runs[runs["condition"].isin(list("ABC"))]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for i, cnd in enumerate("ABC"):
        v = rf.loc[rf["condition"] == cnd, "macro_f1"]
        ax.bar(i, summ.loc[cnd, "macro_f1_mean"], yerr=summ.loc[cnd, "macro_f1_std"], color=col[cnd], capsize=4, width=0.6)
        ax.scatter([i] * len(v), v, color=ink, s=14, zorder=3)
        ax.text(i, summ.loc[cnd, "macro_f1_mean"] + 0.025, f"{summ.loc[cnd, 'macro_f1_mean']:.3f}", ha="center")
    lr = runs.loc[runs["condition"] == "LogReg(B)", "macro_f1"]
    if len(lr):
        ax.axhline(float(lr.iloc[0]), color="#666666", ls="--", lw=1)
        ax.text(-0.45, float(lr.iloc[0]) + 0.012, "Logistic regression on B", ha="left", color="#666666", fontsize=9)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["A  performance", "B  + profile", "C  + role cluster"])
    ax.set_ylim(0, 0.78)
    ax.set_ylabel("Macro-F1, test season")
    ax.set_title("Macro-F1 by condition (bar = mean, dots = seeds)")
    finish(fig, "ex1_macro_f1_by_condition.png")

    # Experiment 2: paired differences
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for i, (cname, key, c2) in enumerate([("B - A", "B_minus_A", col["B"]), ("C - B", "C_minus_B", col["C"])]):
        ax.scatter([i] * len(paired), paired[key], color=c2, s=60, edgecolor="white", zorder=3)
        ax.hlines(paired[key].mean(), i - 0.25, i + 0.25, color=ink, lw=2)
        ax.text(i + 0.3, paired[key].mean(), f"mean {paired[key].mean():+.4f}", va="center")
    ax.axhline(0, color="#888888", ls="--", lw=1)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["B - A", "C - B"])
    ax.set_xlim(-0.5, 1.9)
    ax.set_ylabel("Change in macro-F1 (one dot per seed)")
    ax.set_title("Paired differences")
    finish(fig, "ex2_paired_differences.png")

    # Experiment 3: confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, cnd in zip(axes, "BC"):
        m = pd.read_csv(out / f"confusion_{cnd}.csv", index_col=0)
        ax.imshow(m.values, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(4))
        ax.set_xticklabels(m.columns)
        ax.set_yticks(range(4))
        ax.set_yticklabels(m.index)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{m.values[i, j]:.0%}", ha="center", va="center",
                        color="white" if m.values[i, j] > 0.5 else ink)
        ax.set_title(f"Condition {cnd}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.spines[:].set_visible(False)
    finish(fig, "ex3_confusion_matrices.png")

    # Experiment 4: feature importance in C
    top = fi.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    ax.barh(top["feature"], top["importance"], color=col["C"])
    share = fi.loc[fi["feature"] == "cluster", "importance"].sum()
    ax.set_title(f"Importance in condition C (cluster feature: {share:.1%})")
    ax.set_xlabel("Importance")
    finish(fig, "ex4_feature_importance_C.png")
    log(f"  figures written to {fig_dir}")

# ----------------------------------------------------------------------------------------------- 4. launch
def launch_dashboard(out, port):
    import socket
    env = dict(os.environ, FP_OUT=str(out))
    script = str(Path(__file__).resolve())
    colab = "google.colab" in sys.modules
    cmd = [sys.executable, "-m", "streamlit", "run", script, "--server.port", str(port), "--server.headless", "true",
           "--browser.gatherUsageStats", "false"]
    if colab:
        cmd += ["--server.enableCORS", "false", "--server.enableXsrfProtection", "false"]
    print(f"\nOpening the dashboard on http://localhost:{port}  (stop it with Ctrl+C)\n", flush=True)
    proc = subprocess.Popen(cmd, env=env)
    for _ in range(60):  # wait until the server answers
        try:
            socket.create_connection(("localhost", port), timeout=1).close()
            break
        except OSError:
            time.sleep(1)
    if colab:
        from google.colab import output as colab_output
        colab_output.serve_kernel_port_as_iframe(port, height=900)
        print("If the frame stays blank, open it in a new tab with:  "
              "from google.colab import output; output.serve_kernel_port_as_window(%d)" % port)
    else:
        import webbrowser
        webbrowser.open(f"http://localhost:{port}")
    try:
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()


def main():
    _utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true", help="the default: report settings (kept for compatibility)")
    ap.add_argument("--quick", action="store_true", help="smoke test, unreliable numbers")
    ap.add_argument("--data-dir", default=None, help="folder with local players/appearances/player_valuations csv(.gz)")
    ap.add_argument("--out", default=str(HERE / "project_output"))
    ap.add_argument("--cache-dir", default=str(HERE / "project_output" / "raw_data"))
    ap.add_argument("--no-dashboard", action="store_true")
    ap.add_argument("--skip-pipeline", action="store_true", help="reuse the results already in the output folder")
    ap.add_argument("--port", type=int, default=8501)
    args, _ = ap.parse_known_args()
    args.mode = "quick" if args.quick else "full"
    out = Path(args.out)
    ensure_packages()
    if not args.skip_pipeline:
        run_pipeline(args, out)
    elif not (out / "dashboard_data.csv.gz").exists():
        raise SystemExit(f"No results in {out}. Run once without --skip-pipeline.")
    interactive = "google.colab" in sys.modules or (sys.stdin is not None and sys.stdin.isatty())
    if not args.no_dashboard and interactive:
        launch_dashboard(out, args.port)
    elif not args.no_dashboard:
        print("\nNo terminal detected, so the dashboard is not opened. Open it later with:  python code.py --skip-pipeline")


def run_dashboard():
    """The interactive dashboard (Streamlit). Reads the results written by run_pipeline() in project_output/."""
    import numpy as np
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go
    import streamlit as st
    from pathlib import Path  # noqa: F401

    DATA = os.environ.get("FP_OUT", str(HERE / "project_output"))
    BRACKETS = ["Low", "Medium", "High", "Elite"]
    POSITIONS = ["Attack", "Midfield", "Defender", "Goalkeeper"]
    CL_FEATS = ["goals_p90", "assists_p90", "yellows_p90", "reds_p90", "minutes_per_game"]
    CL_LABEL = {"goals_p90": "Goals /90", "assists_p90": "Assists /90", "yellows_p90": "Yellows /90",
                "reds_p90": "Reds /90", "minutes_per_game": "Minutes /game", "age": "Age", "log_value": "log10 value"}
    LEAGUES = {"GB1": "Premier League", "ES1": "LaLiga", "IT1": "Serie A", "L1": "Bundesliga", "FR1": "Ligue 1",
               "NL1": "Eredivisie", "PO1": "Liga Portugal", "TR1": "Süper Lig", "BE1": "Belgian Pro League",
               "SC1": "Scottish Premiership", "GR1": "Super League Greece", "UKR1": "Ukrainian Premier League",
               "RU1": "Russian Premier League", "DK1": "Superligaen"}

    # Colours: one fixed slot per entity (positions, clusters, conditions), same everywhere.
    SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
    POS_COL = {**dict(zip(POSITIONS, SLOT[:4])), "Unknown": "#9c9c9c"}
    POS_ALL = POSITIONS + ["Unknown"]
    COND_COL = {"A": "#8E9AAF", "B": "#3D7EA6", "C": "#E69F00", "LogReg (B)": "#B9B9B9"}
    INK, INK2, GRID = "#1a1a1a", "#666666", "#e6e6e6"

    st.set_page_config(page_title="Football market value", page_icon="⚽", layout="wide")
    st.markdown(
        """<style>
        .block-container {padding-top: 2.2rem; max-width: 1280px;}
        h1, h2, h3 {color: #1F3864;}
        div[data-testid="stMetricValue"] {font-size: 1.7rem;}
        .callout {border-left: 5px solid #E69F00; background: #FFF8E5; padding: .7rem 1rem; border-radius: 4px; margin: .4rem 0 1rem 0;}
        .note {color: #666; font-size: .88rem;}
        </style>""",
        unsafe_allow_html=True,
    )


    # ---------------------------------------------------------------- helpers
    def eur(v):
        if pd.isna(v):
            return "n/a"
        if v >= 1e6:
            return f"€{v / 1e6:.1f}M".replace(".0M", "M")
        return f"€{v / 1e3:.0f}K"


    def league_label(code):
        return f"{LEAGUES[code]} ({code})" if code in LEAGUES else str(code)


    def style(fig, h=380, legend=True):
        fig.update_layout(template="plotly_white", height=h, margin=dict(l=10, r=10, t=40, b=10),
                          font=dict(family="Inter, Calibri, sans-serif", size=13, color=INK),
                          title_font=dict(size=15, color=INK), showlegend=legend,
                          legend=dict(orientation="h", y=-0.18, title_text=""), hoverlabel=dict(font_size=13))
        fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
        fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
        return fig


    def log_ticks(fig, axis="y"):
        ticks = [1e5, 2e5, 5e5, 1e6, 2e6, 5e6, 1e7, 2e7, 5e7, 1e8, 2e8]
        getattr(fig, f"update_{axis}axes")(tickvals=ticks, ticktext=[eur(t) for t in ticks], minor=dict(showgrid=False, ticks=""))


    def show(fig):
        st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


    @st.cache_data(show_spinner="Loading player data...")
    def load_players():
        path = os.path.join(DATA, "dashboard_data.csv.gz")
        if not os.path.exists(path):
            return None
        df = pd.read_csv(path)
        df["bracket_name"] = df["bracket"].map(dict(enumerate(BRACKETS)))
        df["league_label"] = df["league"].map(league_label)
        df["log_value"] = np.log10(df["value_eur"])
        if "pred_B" in df:
            for c in ("pred_B", "pred_C"):
                df[c + "_name"] = df[c].map(dict(enumerate(BRACKETS)))
        if "name" not in df:
            df["name"] = "Player " + df["player_id"].astype(str)
        for c in ["name", "current_club", "country"]:
            if c not in df:
                df[c] = "Unknown"
            df[c] = df[c].fillna("Unknown")
        return df


    @st.cache_data
    def load_csv(name, **kw):
        path = os.path.join(DATA, name)
        return pd.read_csv(path, **kw) if os.path.exists(path) else None


    @st.cache_data
    def load_info():
        path = os.path.join(DATA, "run_info.json")
        return json.load(open(path)) if os.path.exists(path) else {}


    @st.cache_data
    def cluster_table(df):
        """Readable cluster names + profile z-scores, computed on the training seasons (as in the report)."""
        tr = df[df["split"] == "train"]
        mu, sd = tr[CL_FEATS].mean(), tr[CL_FEATS].std()
        trait_rules = [("reds_p90", 2, ">", "red-card prone"), ("goals_p90", 1.5, ">", "goal scorers"),
                       ("assists_p90", 1.2, ">", "creators"), ("yellows_p90", 1.2, ">", "booking-heavy"),
                       ("minutes_per_game", -0.9, "<", "rotation players"), ("minutes_per_game", 0.9, ">", "full-time"),
                       ("minutes_per_game", 0.5, ">", "regular starters")]
        role = {"Goalkeeper": "Goalkeepers", "Defender": "Defenders", "Midfield": "Midfielders", "Attack": "Attackers"}
        rows, names = [], {}
        for c, d in tr.groupby("cluster"):
            z = (d[CL_FEATS].mean() - mu) / sd
            top = d["position"].value_counts(normalize=True)
            label = role.get(top.index[0], top.index[0]) + ("" if top.iloc[0] >= 0.7 else " (mixed)")
            trait = next((t for f, thr, op, t in trait_rules if (z[f] > thr if op == ">" else z[f] < thr)), "")
            names[c] = f"C{c} · {label}" + (f", {trait}" if trait else "")
            rows.append({"cluster": c, "name": names[c], "players": len(d), "share": len(d) / len(tr),
                         "top_position": top.index[0], "top_share": top.iloc[0], "median_value": d["value_eur"].median(),
                         "mean_age": d["age"].mean(), **{f: z[f] for f in CL_FEATS},
                         "age_z": (d["age"].mean() - tr["age"].mean()) / tr["age"].std(),
                         "log_value_z": (d["log_value"].mean() - tr["log_value"].mean()) / tr["log_value"].std()})
        return pd.DataFrame(rows).sort_values("cluster"), names


    def need_players():
        df = load_players()
        if df is None:
            st.error("No results found. Run `python final_project.py` first: it computes the results this dashboard reads.")
            st.stop()
        return df


    # ---------------------------------------------------------------- sidebar
    st.sidebar.title("⚽ Market value explorer")
    pages = ["Overview", "Cluster explorer", "Player comparison", "Model results", "Value finder"]
    qp = st.query_params.get("page")
    page = st.sidebar.radio("View", pages, index=pages.index(qp) if qp in pages else 0, key="page")
    info = load_info()
    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"Source: Transfermarkt via Kaggle (davidcariboo/player-scores), downloaded {info.get('data_downloaded', 'n/a')}. "
        f"{info.get('modeling_rows', 0):,} player-seasons, {info.get('players', 0):,} players. "
        f"Training seasons {info.get('train_seasons', [0, 0])[0]}–{info.get('train_seasons', [0, 0])[1]}, "
        f"test season {info.get('test_season', 'n/a')}.")
    st.sidebar.caption(
        f"Run settings: {info.get('mode', 'n/a')} mode, {len(info.get('seeds', []))} seeds, "
        f"{info.get('final_trees', 'n/a')} trees, {info.get('tune_candidates', 'n/a')} tuning candidates.")
    st.sidebar.caption("CS 3542 capstone · Fally SEYDI · DAUST")


    # ================================================================ OVERVIEW
    def page_overview():
        df = need_players()
        st.title("Overview: how market values are distributed")
        c1, c2, c3 = st.columns([2, 3, 3])
        smin, smax = int(df["season"].min()), int(df["season"].max())
        seasons = c1.slider("Seasons", smin, smax, (smin, smax))
        pos = c2.multiselect("Position", POS_ALL, default=POS_ALL)
        lg_counts = df["league_label"].value_counts()
        leagues = c3.multiselect("League (empty = all)", list(lg_counts.index), default=[])
        d = df[df["season"].between(*seasons) & df["position"].isin(pos)]
        if leagues:
            d = d[d["league_label"].isin(leagues)]
        if d.empty:
            st.warning("No player-seasons match these filters.")
            return
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Player-seasons", f"{len(d):,}")
        k2.metric("Players", f"{d['player_id'].nunique():,}")
        k3.metric("Median value", eur(d["value_eur"].median()))
        k4.metric("Elite share (≥ €25M)", f"{(d['bracket'] == 3).mean() * 100:.1f}%")

        a, b = st.columns(2)
        fig = px.histogram(d, x="log_value", nbins=60, color_discrete_sequence=[SLOT[0]],
                           labels={"log_value": "Market value (EUR, log scale)"})
        fig.update_traces(marker_line_color="white", marker_line_width=1.2)
        ticks = [1e5, 3e5, 1e6, 3e6, 1e7, 3e7, 1e8]
        fig.update_xaxes(tickvals=[np.log10(t) for t in ticks], ticktext=[eur(t) for t in ticks])
        fig.update_layout(title="Values are right-skewed: most players are cheap", yaxis_title="Player-seasons")
        for e in info.get("bracket_edges_eur", [1e6, 5e6, 25e6]):
            fig.add_vline(x=np.log10(e), line_dash="dash", line_color=INK2, line_width=1)
        with a:
            show(style(fig, legend=False))
        fig = px.box(d, x="position", y="value_eur", log_y=True, color="position", color_discrete_map=POS_COL,
                     category_orders={"position": POS_ALL}, labels={"value_eur": "Market value (EUR)", "position": ""})
        log_ticks(fig)
        fig.update_layout(title="Value by position (dashed lines in the left chart = bracket edges)")
        with b:
            show(style(fig, legend=False))

        a, b = st.columns(2)
        med = d.groupby(["season", "position"])["value_eur"].median().reset_index()
        fig = px.line(med, x="season", y="value_eur", color="position", color_discrete_map=POS_COL, markers=True,
                      category_orders={"position": POS_ALL}, labels={"value_eur": "Median value (EUR)", "season": ""})
        fig.update_layout(title="Median value by season: values inflate over time")
        fig.update_traces(marker=dict(size=7), line=dict(width=2.2))
        with a:
            show(style(fig))
        top_lg = d["league_label"].value_counts().head(12).index
        lg = d[d["league_label"].isin(top_lg)].groupby("league_label")["value_eur"].median().sort_values()
        fig = px.bar(lg, orientation="h", color_discrete_sequence=[SLOT[0]], labels={"value": "Median value (EUR)", "league_label": ""})
        fig.update_layout(title="Median value in the 12 best-represented leagues")
        with b:
            show(style(fig, legend=False))

        with st.expander("Data quality: what cleaning removed and what was missing", expanded=False):
            cl, ms = load_csv("cleaning_log.csv"), load_csv("missing_values.csv", index_col=0)
            x, y = st.columns([3, 2])
            if cl is not None:
                cl = cl.rename(columns={"step": "Step", "rows_before": "Rows before", "rows_after": "Rows after", "removed": "Removed"})
                x.dataframe(cl[["Step", "Rows before", "Rows after", "Removed"]], hide_index=True, width="stretch")
            if ms is not None:
                fig = px.bar(ms["pct_missing"], orientation="h", color_discrete_sequence=[SLOT[1]],
                             labels={"value": "% of rows missing", "index": ""})
                fig.update_layout(title="Missing values in the modeling table")
                with y:
                    show(style(fig, h=300, legend=False))
            if cl is not None:
                dup = cl.loc[cl["Step"].str.contains("exact duplicate"), "Removed"]
                n_dup = int(dup.iloc[0]) if len(dup) else 0
                st.caption(f"{n_dup:,} exact duplicate rows were removed. Rows that look alike but differ by competition "
                           "are different appearances and are kept.")


    # ================================================================ CLUSTER EXPLORER
    def page_clusters():
        df = need_players()
        ct, names = cluster_table(df)
        cols = {c: SLOT[i % 8] for i, c in enumerate(sorted(names))}
        st.title("Cluster explorer: player-role profiles")
        st.caption("K-Means on per-90 goals, assists, cards, minutes per game and position. The map is a 2-D PCA projection.")
        c1, c2, c3 = st.columns([2, 3, 3])
        seasons = c1.slider("Seasons", int(df["season"].min()), int(df["season"].max()),
                            (int(df["season"].min()), int(df["season"].max())))
        pos = c2.multiselect("Position", POS_ALL, default=POS_ALL)
        focus = c3.selectbox("Focus on one cluster", ["All clusters"] + [names[c] for c in sorted(names)])
        d = df[df["season"].between(*seasons) & df["position"].isin(pos)].copy()
        if d.empty:
            st.warning("No player-seasons match these filters.")
            return
        d["cluster_name"] = d["cluster"].map(names)
        s = d.sample(min(len(d), 9000), random_state=1)
        s["shown"] = np.where((focus == "All clusters") | (s["cluster_name"] == focus), s["cluster_name"], "Other clusters")
        cmap = {names[c]: cols[c] for c in names}
        cmap["Other clusters"] = "#d0d0d0"
        order = [names[c] for c in sorted(names)] + ["Other clusters"]
        fig = px.scatter(s, x="pc1", y="pc2", color="shown", color_discrete_map=cmap, category_orders={"shown": order},
                         hover_name="name", opacity=0.65,
                         hover_data={"shown": False, "pc1": False, "pc2": False, "season": True, "position": True,
                                     "value_eur": ":,.0f"},
                         labels={"pc1": "PC1", "pc2": "PC2", "value_eur": "Value (EUR)"})
        fig.update_traces(marker=dict(size=6, line=dict(width=0)))
        fig.update_layout(title=f"{len(s):,} player-seasons" + (" (random sample)" if len(s) < len(d) else ""))
        show(style(fig, h=470))

        prof = ct.set_index("name")[CL_FEATS + ["age_z", "log_value_z"]]
        prof.columns = [CL_LABEL[c] for c in CL_FEATS] + ["Age", "log10 value"]
        fig = px.imshow(prof.round(2), text_auto=True, aspect="auto", color_continuous_scale="RdBu_r",
                        zmin=-2, zmax=2, labels=dict(color="z-score"))
        fig.update_layout(title="What each cluster looks like (z-score vs all players, training seasons)", yaxis_title=None)
        fig.update_xaxes(side="top")
        show(style(fig, h=440, legend=False))
        tab = ct[["name", "players", "share", "median_value", "mean_age"]].copy()
        tab["share"] = (tab["share"] * 100).round(1)
        tab["median_value"] = tab["median_value"].map(eur)
        tab["mean_age"] = tab["mean_age"].round(1)
        tab.columns = ["Cluster", "Player-seasons", "Share %", "Median value", "Mean age"]
        st.markdown("**Cluster sizes (training seasons)**")
        st.dataframe(tab, hide_index=True, width="stretch")
        st.markdown("**Most valuable player-seasons in the selection**")
        top = d if focus == "All clusters" else d[d["cluster_name"] == focus]
        top = top.sort_values("value_eur", ascending=False).head(15)
        out = top[["name", "season", "position", "cluster_name", "current_club", "age", "value_eur"]].copy()
        out["value_eur"] = out["value_eur"].map(eur)
        out.columns = ["Player", "Season", "Position", "Cluster", "Current club", "Age", "Value"]
        st.dataframe(out.round({"Age": 1}), hide_index=True, width="stretch")
        ks = load_csv("k_selection.csv")
        sil = (f"The silhouette score stays between {ks['silhouette'].min():.2f} and {ks['silhouette'].max():.2f} for "
               f"k = {int(ks['k'].min())}–{int(ks['k'].max())}, so k = {len(names)} is a useful segmentation, not a sharp natural "
               "number of groups. ") if ks is not None else ""
        st.caption(f"Finding: the clusters are readable roles. {sil}'Current club' is the club today, not in that season.")


    # ================================================================ PLAYER COMPARISON
    def page_compare():
        df = need_players()
        ct, names = cluster_table(df)
        st.title("Player comparison")
        idx = (df.sort_values("season").groupby("player_id")
               .agg(name=("name", "last"), position=("position", "last"), last=("season", "max"), peak=("value_eur", "max"))
               .reset_index().sort_values("peak", ascending=False))
        idx["label"] = idx["name"] + " · " + idx["position"] + " · " + idx["last"].astype(str)
        lab2id = dict(zip(idx["label"], idx["player_id"]))
        c1, c2 = st.columns([4, 1])
        default = list(idx["label"].head(2))
        chosen = c1.multiselect("Players (type to search, up to 4)", list(idx["label"]), default=default, max_selections=4)
        seasons = sorted(df["season"].unique())
        season = c2.selectbox("Season", seasons, index=len(seasons) - 1)
        if not chosen:
            st.info("Pick at least one player.")
            return
        ids = [lab2id[c] for c in chosen]
        pool = df[df["season"] == season]
        metrics = {"goals_p90": "Goals/90", "assists_p90": "Assists/90", "minutes_per_game": "Min/game",
                   "games": "Games", "minutes": "Minutes", "yellows_p90": "Few cards"}
        rows, fig = [], go.Figure()
        for i, pid in enumerate(ids):
            r = pool[pool["player_id"] == pid]
            nm = idx.loc[idx["player_id"] == pid, "name"].iloc[0]
            if r.empty:
                st.warning(f"{nm} has no qualifying season in {season} (needs 450+ minutes and a valuation).")
                continue
            r = r.iloc[0]
            peers = pool[pool["position"] == r["position"]]
            pct = {}
            for m, lbl in metrics.items():
                p = (peers[m] < r[m]).mean() * 100 + (peers[m] == r[m]).mean() * 50
                pct[lbl] = 100 - p if m == "yellows_p90" else p
            vals = list(pct.values())
            fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=list(pct) + [list(pct)[0]], name=nm, fill="toself",
                                          opacity=0.55, line=dict(color=SLOT[i], width=2.5), fillcolor=SLOT[i]))
            rows.append({"Player": nm, "Position": r["position"], "Cluster": names.get(r["cluster"], r["cluster"]),
                         "Age": round(r["age"], 1), "Club (current)": r["current_club"], "League": r["league_label"],
                         "Games": int(r["games"]), "Minutes": int(r["minutes"]), "Goals /90": round(r["goals_p90"], 2),
                         "Assists /90": round(r["assists_p90"], 2), "Value": eur(r["value_eur"]),
                         "Bracket": BRACKETS[int(r["bracket"])]})
        if rows:
            a, b = st.columns([2, 3])
            fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100], gridcolor=GRID, tickfont=dict(size=10)),
                                         angularaxis=dict(gridcolor=GRID)),
                              title=f"Percentile vs players of the same position, {season}")
            fig = style(fig, h=430)
            fig.update_layout(margin=dict(l=75, r=75, t=50, b=10))
            with a:
                show(fig)
            hist = df[df["player_id"].isin(ids)].sort_values("season")
            f2 = px.line(hist, x="season", y="value_eur", color="name", markers=True, log_y=True,
                         color_discrete_sequence=SLOT, labels={"value_eur": "Market value (EUR, log)", "season": ""})
            f2.update_traces(marker=dict(size=8), line=dict(width=2.5))
            log_ticks(f2)
            f2.update_layout(title="Market value over the seasons")
            with b:
                show(style(f2, h=430))
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Percentiles compare a player with everyone in the same position and season. Goals and assists are per 90 minutes. "
                   "The data has no passing or defending statistics, so defenders and goalkeepers are described mostly by minutes and cards.")


    # ================================================================ MODEL RESULTS
    def page_model():
        st.title("Model results: does the role cluster help?")
        summ, runs = load_csv("experiment_summary.csv", index_col=0), load_csv("experiment_runs.csv")
        paired, posf1 = load_csv("paired_differences.csv"), load_csv("per_position_f1.csv", index_col=0)
        rob, gain = load_csv("robustness_season_relative.csv", index_col=0), load_csv("per_position_gain_C_minus_B.csv", index_col=0)
        if summ is None or paired is None:
            st.error("The experiment results are missing. Run `python final_project.py` first.")
            return
        cb, ba = paired["C_minus_B"], paired["B_minus_A"]
        _pt = load_csv("paired_tests.csv")
        ptest = float(_pt.loc[_pt["comparison"] == "C - B", "p_value"].iloc[0]) if _pt is not None else None
        thr = summ.loc["B", "macro_f1_std"]
        h1 = cb.mean() > 0 and cb.mean() > thr
        st.markdown(
            f"<div class='callout'><b>Hypothesis H1 (C beats B by more than one standard deviation): "
            f"{'SUPPORTED' if h1 else 'NOT SUPPORTED'}.</b><br>"
            f"C − B = {cb.mean():+.4f} macro-F1 (positive in {(cb > 0).sum()}/{len(cb)} seeds; threshold {thr:.4f}"
        f"{'; paired t-test p = %.3f' % ptest if ptest is not None else ''}). "
            f"B − A = {ba.mean():+.3f}: adding the profile (age, height, position, foot, league) "
            f"{'improves' if ba.mean() > 0 else 'does not improve'} the prediction"
            f"{'; adding the cluster on top of it gives no gain beyond seed noise.' if not h1 else ', and the cluster adds a gain beyond seed noise.'}</div>",
            unsafe_allow_html=True)
        t1, t2, t3, t4 = st.tabs(["Conditions", "Paired differences", "By position", "Robustness and importance"])
        with t1:
            d = summ.reset_index()
            d["label"] = d["condition"].map({"A": "A · performance", "B": "B · + profile", "C": "C · + role cluster"})
            lr = runs[runs["condition"] == "LogReg(B)"] if runs is not None else None
            bars = [(r.label, r.macro_f1_mean, r.macro_f1_std, r.condition) for r in d.itertuples()]
            if lr is not None and len(lr):
                bars.append(("LogReg · on B", float(lr["macro_f1"].iloc[0]), 0, "LogReg (B)"))
            fig = go.Figure(go.Bar(x=[b[0] for b in bars], y=[b[1] for b in bars], marker_color=[COND_COL[b[3]] for b in bars],
                                   error_y=dict(type="data", array=[b[2] for b in bars], color=INK2),
                                   text=[f"{b[1]:.3f}" for b in bars], textposition="outside"))
            fig.update_layout(title=f"Macro-F1 on the {info.get('test_season', 2025)} test season (mean ± std over {len(paired)} seeds)",
                              yaxis=dict(range=[0, 0.75], title="Macro-F1"))
            a, b = st.columns([3, 2])
            with a:
                show(style(fig, legend=False))
            with b:
                t = summ.reset_index().rename(columns={"condition": "Cond.", "macro_f1_mean": "Macro-F1", "macro_f1_std": "Std",
                                                       "acc_mean": "Accuracy", "elite_recall_mean": "Elite recall"})
                st.dataframe(t[["Cond.", "Macro-F1", "Std", "Accuracy", "Elite recall"]], hide_index=True, width="stretch")
                st.caption("Same Random Forest, split, thresholds and tuning budget for A, B, C. Only the feature set changes.")
        with t2:
            long = pd.concat([pd.DataFrame({"comparison": "B − A", "seed": paired["seed"], "diff": ba}),
                              pd.DataFrame({"comparison": "C − B", "seed": paired["seed"], "diff": cb})])
            fig = px.strip(long, x="comparison", y="diff", color="comparison", hover_data=["seed"],
                           color_discrete_map={"B − A": COND_COL["B"], "C − B": COND_COL["C"]},
                           labels={"diff": "Change in macro-F1", "comparison": ""})
            fig.update_traces(marker=dict(size=12, line=dict(width=2, color="white")))
            fig.add_hline(y=0, line_dash="dash", line_color=INK2)
            for lbl, v in (("B − A", ba.mean()), ("C − B", cb.mean())):
                fig.add_annotation(x=lbl, y=v, text=f"mean {v:+.3f}", showarrow=False, xshift=95, font=dict(size=13, color=INK))
            fig.update_layout(title="One dot per seed: adding the profile helps a lot; adding the cluster does not")
            show(style(fig, legend=False))
        with t3:
            if posf1 is not None:
                long = posf1.reset_index().melt(id_vars="condition", var_name="position", value_name="f1")
                long["position"] = long["position"].str.replace("f1_", "")
                fig = px.bar(long, x="position", y="f1", color="condition", barmode="group", color_discrete_map=COND_COL,
                             category_orders={"position": POSITIONS, "condition": ["A", "B", "C"]},
                             labels={"f1": "Macro-F1", "position": "", "condition": "Condition"})
                fig.update_layout(title="Macro-F1 by position (mean over seeds)")
                a, b = st.columns([3, 2])
                with a:
                    show(style(fig))
                with b:
                    if gain is not None:
                        g = gain.reset_index().rename(columns={"index": "Position", "mean_C_minus_B": "C − B", "std": "Std"})
                        st.markdown("**C − B by position**")
                        st.dataframe(g, hide_index=True, width="stretch")
                        big = int((g["C − B"].abs() > g["Std"]).sum())
                        st.caption(f"{big} of {len(g)} positions show a C − B change larger than its own seed-to-seed std; "
                                   "compare with the hypothesis that defenders and midfielders would gain most.")
        with t4:
            a, b = st.columns(2)
            if rob is not None:
                with a:
                    st.markdown("**Robustness: brackets defined inside each season (seed 0)**")
                    st.dataframe(rob.reset_index().rename(columns={"index": "Cond."}), hide_index=True, width="stretch")
                    same = (rob.loc["C", "macro_f1"] - rob.loc["B", "macro_f1"] > 0) == (cb.mean() > 0)
                    st.caption(f"With season-relative brackets, C − B = {rob.loc['C', 'macro_f1'] - rob.loc['B', 'macro_f1']:+.4f} and "
                               f"B − A = {rob.loc['B', 'macro_f1'] - rob.loc['A', 'macro_f1']:+.3f}: "
                               f"{'same direction as the main result, so it is not caused by value inflation over time.' if same else 'a different direction from the main result: read the main result with care.'}")
            fi = load_csv("feature_importance_C.csv")
            if fi is not None:
                share = fi.loc[fi["feature"] == "cluster", "importance"].sum()
                top = fi.head(15).iloc[::-1]
                fig = px.bar(top, x="importance", y="feature", orientation="h", labels={"importance": "Importance", "feature": ""},
                             color_discrete_sequence=[COND_COL["C"]])
                fig.update_layout(title=f"Top 15 importances in condition C (cluster feature: {share:.1%} of the total)")
                with b:
                    show(style(fig, h=440, legend=False))
            cms = [(c, load_csv(f"confusion_{c}.csv", index_col=0)) for c in "BC"]
            if all(m is not None for _, m in cms):
                st.markdown("**Confusion matrices on the test season** (share of each true bracket predicted as each bracket)")
                x1, x2 = st.columns(2)
                for col, (c, m) in zip((x1, x2), cms):
                    fg = px.imshow(m, text_auto=".0%", color_continuous_scale="Blues", zmin=0, zmax=1, aspect="auto",
                                   labels=dict(x="Predicted", y="True", color="share"))
                    fg.update_layout(title=f"Condition {c}")
                    with col:
                        show(style(fg, h=360, legend=False))


    # ================================================================ VALUE FINDER
    def page_finder():
        df = need_players()
        ct, names = cluster_table(df)
        test = df[(df["split"] == "test") & df["pred_B"].notna()].copy() if "pred_B" in df else pd.DataFrame()
        if test.empty:
            st.error("The data file has no test-season predictions. Run `python final_project.py` again.")
            return
        season = int(test["season"].iloc[0])
        st.title(f"Value finder: players the model places in a higher bracket ({season})")
        _sm = load_csv("experiment_summary.csv", index_col=0)
        f1b = f"{_sm.loc['B', 'macro_f1_mean']:.2f}" if _sm is not None else "n/a"
        st.markdown("<div class='callout'>Leads for scouts, not trading advice. The model sees only goals, assists, cards, minutes, "
                    "age, height, foot, position and league. It does not see club, contract, injuries or fame, and its macro-F1 on "
                    f"this season is about {f1b}.</div>", unsafe_allow_html=True)
        test["cluster_name"] = test["cluster"].map(names)
        c1, c2, c3, c4 = st.columns([2, 2, 2, 2])
        mode = c1.radio("Show", ["Predicted higher than listed", "Predicted lower than listed"], horizontal=False)
        model = c2.radio("Model", ["B (profile)", "C (profile + cluster)", "Both agree"])
        pos = c3.multiselect("Position", POS_ALL, default=POS_ALL)
        amin, amax = int(test["age"].min()), int(test["age"].max())
        age = c4.slider("Age", amin, amax, (amin, min(amax, 30)))
        d1, d2, d3 = st.columns([3, 3, 2])
        lg = d1.multiselect("League (empty = all)", list(test["league_label"].value_counts().index), default=[])
        cl = d2.multiselect("Cluster (empty = all)", [names[c] for c in sorted(names)], default=[])
        pmin = d3.slider("Min. probability", 0.3, 0.9, 0.5, 0.05)
        t = test[test["position"].isin(pos) & test["age"].between(*age)]
        if lg:
            t = t[t["league_label"].isin(lg)]
        if cl:
            t = t[t["cluster_name"].isin(cl)]
        up = mode.startswith("Predicted higher")

        def prob(prefix):
            cols = {b: t[f"{prefix}_{BRACKETS[b]}"] for b in range(4)}
            higher = sum(cols[b] * (b > t["bracket"]) for b in range(4))
            lower = sum(cols[b] * (b < t["bracket"]) for b in range(4))
            return higher if up else lower

        t = t.assign(p_B=prob("pB"), p_C=prob("pC"))
        pred_dir = (lambda c: t[c] > t["bracket"]) if up else (lambda c: t[c] < t["bracket"])
        if model.startswith("B"):
            mask, t["score"] = pred_dir("pred_B"), t["p_B"]
        elif model.startswith("C"):
            mask, t["score"] = pred_dir("pred_C"), t["p_C"]
        else:
            mask, t["score"] = pred_dir("pred_B") & pred_dir("pred_C"), (t["p_B"] + t["p_C"]) / 2
        res = t[mask & (t["score"] >= pmin)].sort_values("score", ascending=False)
        k1, k2, k3 = st.columns(3)
        k1.metric("Players flagged", f"{len(res):,}", help=f"out of {len(t):,} in the current filters")
        k2.metric("Exact bracket hit rate (B), filtered", f"{(t['pred_B'] == t['bracket']).mean() * 100:.0f}%" if len(t) else "n/a")
        k3.metric("Within one bracket (B), filtered", f"{((t['pred_B'] - t['bracket']).abs() <= 1).mean() * 100:.0f}%" if len(t) else "n/a")
        if res.empty:
            st.info("No player matches. Lower the minimum probability or widen the filters.")
            return
        top = res.head(15).iloc[::-1]
        fig = px.bar(top, x="score", y=top["name"] + " (" + top["position"] + ")", orientation="h",
                     color_discrete_sequence=[SLOT[0] if up else SLOT[1]],
                     hover_data={"value_eur": ":,.0f", "bracket_name": True}, labels={"score": "Probability", "y": ""})
        fig.update_layout(title=f"Top 15 by probability that the true bracket is {'higher' if up else 'lower'}", xaxis=dict(range=[0, 1.1]))
        fig.update_traces(texttemplate="%{x:.0%}", textposition="outside")
        show(style(fig, h=480, legend=False))
        out = res[["name", "score", "position", "age", "bracket_name", "pred_B_name", "pred_C_name", "value_eur", "league_label",
                   "current_club", "cluster_name"]].copy()
        out["age"] = out["age"].round(1)
        out.columns = ["Player", "Probability", "Position", "Age", "Listed bracket", "Model B", "Model C", "Value (EUR)", "League",
                       "Current club", "Cluster"]
        st.dataframe(out, hide_index=True, width="stretch", height=420,
                     column_config={"Value (EUR)": st.column_config.NumberColumn(format="%d"),
                                    "Probability": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})
        st.download_button("Download the table (CSV)", out.to_csv(index=False).encode("utf-8"), "value_finder.csv", "text/csv")
        st.caption(f"Brackets (EUR): Low < {eur(info.get('bracket_edges_eur', [1e6])[0])}, Medium < {eur(info.get('bracket_edges_eur', [1e6, 5e6])[1])}, "
                   f"High < {eur(info.get('bracket_edges_eur', [1e6, 5e6, 25e6])[2])}, Elite above. Probability = the model's probability "
                   "that the player's bracket is higher (or lower) than the listed one.")


    {"Overview": page_overview, "Cluster explorer": page_clusters, "Player comparison": page_compare,
     "Model results": page_model, "Value finder": page_finder}[page]()


if in_streamlit():
    run_dashboard()
elif __name__ == "__main__":
    main()
