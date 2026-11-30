# Meetup Event Recommender — DSA 4060XA

**Option 25: Event Recommender System** · USIU-Africa

A Top-N event recommender built from the public Meetup event-based social network (EBSN) dataset. The pipeline compares a popularity baseline, group-based content filtering, neighbourhood collaborative filtering, PureSVD, implicit ALS and a hybrid model.

## 1. Dataset and scope

Source: [wuyuehit/meetup_dataset](https://github.com/wuyuehit/meetup_dataset). The repository documents two kinds of relationships: user-event participation, event-group hosting, and user-group membership. This project uses the user-event edges as implicit positive feedback and event-group links as the available event-content feature.

The published description of the underlying Meetup EBSN reports approximately 5.15 million users, 5.18 million events and 42.73 million RSVPs/participations. The repository splits user-event edges across `user_event-0.csv.zip` and `user_event-1.zip`; `event_group.csv.zip` maps events to their hosting groups.

**Important data limitation:** this GitHub release is a graph edge-list, not a rich event catalogue. It does not provide event title, description, date, venue, city, country, price, attendance count, or explicit negative feedback in the files used here. Do not invent these fields. The content-based component therefore uses hosting-group identity only; collaborative models use user-event participation.

The pipeline applies iterative k-core filtering (default user degree ≥3, event degree ≥3), then samples up to 30,000 interaction edges (seed 42). It checks the coursework minimum of 500 users, 500 events and 10,000 interactions before continuing. **The actual retained counts are generated only after you download and run the data.** They are not pre-filled with estimates.

## 2. Setup

Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

Download the source data:

```bash
bash scripts/download_data.sh
```

If using Windows without Bash, download/clone the repository manually and copy these files into `data/raw/`:
- `user_event-0.csv.zip`
- `user_event-1.zip`
- `event_group.csv.zip`

Then run:

```bash
python scripts/run_pipeline.py
```

The script creates cleaned tables, a 70/10/20 per-user random split, validation-tuned models and:
- `results/model_comparison.csv`
- `results/sample_recommendations.csv`
- `data/cleaned/cleaning_log.txt`

Run the interactive prototype after the pipeline:

```bash
streamlit run app/app.py
```

## 3. Models

| Model | Role |
|---|---|
| Popularity | Non-personalised baseline: most interacted-with events |
| Group content | Content profile from events' hosting-group IDs |
| ItemKNN | Similar-event collaborative filtering |
| PureSVD | Latent-factor model |
| Implicit ALS | Confidence-weighted matrix factorisation for implicit feedback |
| Hybrid | 70% ALS + 30% group-content score (weights are a documented starting configuration; tune/justify with validation) |

Hyperparameters for SVD, ALS and ItemKNN are selected on validation data. Test data is reserved for final comparison. Metrics include Precision@K, Recall@K, NDCG@K, HitRate@K, catalogue coverage, novelty, intra-list diversity and exposure Gini.

## 4. Project structure

```text
src/                 data preparation, recommender models, evaluation
notebooks/           six-stage coursework workflow
scripts/             data download and reproducible pipeline
app/                 Streamlit prototype
data/raw/            source archives (not committed)
data/cleaned/        generated interactions, events, users and splits
results/             generated metrics and example recommendations
docs/                data card, plan, report template and defence notes
```

## 5. Responsible recommendation

Discuss at least: (1) popularity/exposure concentration, measured with coverage and exposure Gini; (2) cold-start users/events and fallback behaviour; (3) privacy risks in attendance/participation traces; (4) diversity and filter bubbles, measured with intra-list diversity and novelty. This release contains identifiers and participation links, so do not publish raw edge-level data or attempt to identify people. No demographic or sensitive attributes are used for ranking.

## 6. Limitations and academic integrity

This is offline evaluation on historical participation edges. Participation is an implicit positive signal, not proof that a user liked the event. There are no timestamps in the used edge files, so the split is random rather than temporal. Events are represented only by their hosting-group ID. Results may not generalise to current Meetup events.

Run the code yourself and report only values from your generated CSVs. Complete the report in your own words, explain every model and metric during the defence, and disclose AI assistance according to course rules. The repository does not contain the raw data or fabricated model scores.
