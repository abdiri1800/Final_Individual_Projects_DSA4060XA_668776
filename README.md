# Meetup Event Recommender — DSA 4060XA

**Option 25: Event Recommender System** · USIU-Africa
**Name:** Abdirisak Hussein
**Student ID:** 668776

A Top-N event recommender built using the public Meetup Event-Based Social Network (EBSN) dataset. The project compares six recommendation approaches: popularity-based recommendation, group-based content filtering, ItemKNN collaborative filtering, PureSVD, implicit-feedback ALS and a hybrid model.

## 1\. Dataset and Scope

**Dataset source:** [wuyuehit/meetup\_dataset](https://github.com/wuyuehit/meetup_dataset)

The repository contains relationships between users, events and hosting groups. This project uses:

* User-event participation edges as implicit positive feedback.
* Event-group relationships as the available event-content feature.

The underlying Meetup EBSN dataset is described as containing approximately 5.15 million users, 5.18 million events and 42.73 million RSVPs/participations. The repository distributes user-event relationships across `user\_event-0.csv.zip` and `user\_event-1.zip`, with `event\_group.csv.zip` providing event-to-group relationships.

### Important data limitation

The GitHub release used in this project is a graph edge-list dataset, not a rich event catalogue. It does not provide event titles, descriptions, dates, venues, cities, countries, prices or explicit negative feedback.

Consequently:

* Event IDs are used as event identifiers, not event names.
* Group IDs represent hosting-group identifiers.
* The content-based model uses hosting-group identity as its available content feature.
* The prototype displays event IDs and hosting-group IDs rather than inventing event names or locations.

The system demonstrates personalised event recommendation from historical participation patterns. It does not currently provide geographical event discovery or recommendations based on actual event descriptions.

### Data preparation and sampling

The pipeline performs iterative k-core filtering using minimum user and event interaction thresholds (default: 3).

It then uses event-centred sampling:

1. Selects up to 2,000 popular events.
2. Selects up to 1,500 highly active users from the resulting event pool.
3. Retains up to 20 interactions per selected user.
4. Uses a reproducible random seed of 42.

**Actual dataset used in the completed experiment:**

|Statistic|Result|
|-|-:|
|Unique raw interactions|21,144,686|
|Interactions after full-graph k-core|17,612,996|
|Sampled interactions|30,000|
|Sampled users|1,500|
|Sampled events|1,645|
|Median interactions per user|20|
|Median interactions per event|14|

The sampled dataset exceeds the coursework minimum of 500 users, 500 events and 10,000 interactions.

The sample is deliberately event-centred and should not be interpreted as a random or representative sample of the entire Meetup network.

## 2\. Setup and Installation

Python 3.10 or later is recommended.

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\\Scripts\\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Download the source dataset

Run:

```bash
bash scripts/download\_data.sh
```

On Windows without Bash, download or clone the dataset manually and place these archives in `data/raw/`:

* `user\_event-0.csv.zip`
* `user\_event-1.zip`
* `event\_group.csv.zip`

### Run the recommendation pipeline

From the project root:

```bash
python scripts/run\_pipeline.py
```

The pipeline performs data preparation, sampling, train-validation-test splitting, model tuning, recommendation generation and evaluation.

Generated outputs include:

* `data/cleaned/interactions.csv`
* `data/cleaned/events.csv`
* `data/cleaned/users.csv`
* `data/cleaned/train.csv`
* `data/cleaned/val.csv`
* `data/cleaned/test.csv`
* `results/model\_comparison.csv`
* `results/sample\_recommendations.csv`
* `data/cleaned/cleaning\_log.txt`

### Launch the Gradio prototype

The interactive prototype uses Gradio to display recommendations and model performance from the generated project outputs.

Install Gradio if it is not already included in the requirements:

```bash
pip install gradio
```

Launch the application:

```bash
python app/app.py
```

The application allows users to:

* Select a demonstration user.
* Select a recommendation algorithm.
* Choose five or ten recommendations.
* Generate and view ranked event recommendations.
* Compare model performance.
* Review dataset and methodology information.

**Note:** The prototype displays precomputed recommendations from the pipeline output. It does not currently connect to live Meetup services or retrieve real-time event listings.

## 3\. Recommendation Models

Six recommendation approaches are implemented and compared.

|Model|Description|
|-|-|
|Popularity|Non-personalised baseline ranking events by interaction frequency.|
|Group content-based|Uses event hosting-group identity to recommend events with similar group features.|
|ItemKNN|Item-item collaborative filtering using similarities between event interaction patterns.|
|PureSVD|Latent-factor recommendation using matrix factorisation.|
|Implicit ALS|Confidence-weighted matrix factorisation designed for implicit feedback.|
|Hybrid|Combines ALS collaborative scores (70%) with group-based content scores (30%).|

Hyperparameters for ItemKNN, PureSVD and ALS are selected using validation data. The test set is reserved for final model evaluation.

## 4\. Experimental Design and Evaluation

The interaction dataset is split independently for each eligible user:

|Dataset partition|Interactions|Percentage|
|-|-:|-:|
|Training|21,000|70%|
|Validation|3,000|10%|
|Testing|6,000|20%|
|**Total**|**30,000**|**100%**|

The experiment uses a random per-user split rather than a chronological split because the selected interaction files do not contain timestamps.

Of the 6,000 test interactions:

* 5,962 are warm-start interactions involving events observed in training.
* 38 are cold-start interactions involving events not observed in training.

The ranking evaluation covers 1,499 users with eligible warm-start test interactions.

### Accuracy metrics

* **Precision@K:** Proportion of recommended events that are relevant.
* **Recall@K:** Proportion of relevant test events retrieved.
* **NDCG@K:** Measures ranking quality while assigning greater importance to relevant events ranked higher.
* **Hit Rate@K:** Proportion of evaluated users receiving at least one relevant recommendation.

### Beyond-accuracy metrics

* **Catalogue coverage:** Fraction of available events recommended.
* **Novelty:** Measures how uncommon recommended events are based on training popularity.
* **Intra-list diversity (ILD):** Measures dissimilarity between events in the same recommendation list using the available group-feature representation.
* **Exposure Gini:** Measures how concentrated recommendation exposure is across the event catalogue.
* **Average recommendation popularity:** Measures the average training interaction frequency of recommended events.

## 5\. Experimental Results

The following results were obtained from the completed pipeline run.

### Accuracy comparison

|Model|Precision@10|Recall@10|NDCG@10|Hit Rate@10|
|-|-:|-:|-:|-:|
|Popularity|0.0147|0.0369|0.0237|0.1001|
|Group content-based|0.0131|0.0327|0.0195|0.0941|
|ItemKNN|**0.1261**|**0.3169**|**0.2403**|**0.7158**|
|PureSVD|0.1178|0.2953|0.2231|0.6558|
|Implicit ALS|0.1209|0.3040|0.2261|0.7098|
|Hybrid|0.1196|0.3006|0.2233|0.7038|

### Key findings

ItemKNN achieved the strongest ranking accuracy across the reported Precision@10, Recall@10, NDCG@10 and Hit Rate@10 metrics.

ALS and PureSVD also performed substantially better than the popularity and group-content baselines.

The results demonstrate that collaborative filtering is particularly effective for this dataset, where user-event participation history is available but descriptive event metadata is limited.

The hybrid model did not outperform the standalone collaborative filtering models in ranking accuracy in this experiment.

These results are specific to the sampled dataset, selected models and evaluation procedure; they should not be interpreted as performance guarantees for the entire Meetup network.

## 6\. Interactive Prototype

The Gradio application provides a simple interface for demonstrating the recommender system.

Its main sections are:

1. **Personalized Recommendations:** Select a demonstration user, choose an algorithm and generate five or ten ranked event recommendations.
2. **Model Performance:** Review the comparative evaluation results for the six recommendation models.
3. **Dataset and Methodology:** Review the dataset, sampling approach, experimental design and limitations.

Recommendations are displayed using event identifiers, hosting-group identifiers, ranking positions and model scores.

Recommendation scores represent model-specific ranking values. They are not probabilities and should not be compared directly across different algorithms.

## 7\. Project Structure

```text
DSA4060XA-Recommender-Project/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── cleaned/
│       ├── interactions.csv
│       ├── events.csv
│       ├── users.csv
│       ├── train.csv
│       ├── val.csv
│       ├── test.csv
│       └── cleaning\_log.txt
│
├── notebooks/
│
├── results/
│   ├── model\_comparison.csv
│   └── sample\_recommendations.csv
│
├── scripts/
│   ├── download\_data.sh
│   └── run\_pipeline.py
│
├── src/
│   ├── data\_prep.py
│   ├── recommender.py
│   └── evaluation.py
│
├── docs/
│
├── requirements.txt
└── README.md
```

Raw source archives and generated data should not be committed to GitHub unless there is a specific reason and permission to do so.

## 8\. Responsible Recommendation

Several responsible recommendation considerations are relevant to this project:

1. **Popularity and exposure concentration:** Popularity-based recommendations can repeatedly expose already popular events. Catalogue coverage and exposure Gini help assess this issue.
2. **Cold-start challenges:** New users and events with little or no interaction history cannot be effectively modelled using collaborative filtering alone.
3. **Privacy:** User-event participation records can reveal behavioural patterns. Raw interaction-level data should not be published unnecessarily.
4. **Diversity and filter bubbles:** Recommending only similar events may restrict discovery. Novelty and intra-list diversity provide additional perspectives on recommendation quality.
5. **Data limitations:** The absence of event descriptions and location information limits the system's ability to provide contextual or geographically relevant recommendations.

No demographic or sensitive personal attributes are used for ranking.

## 9\. Limitations and Future Improvements

### Current limitations

* Event titles, descriptions, dates and geographical locations are unavailable in the selected dataset release.
* Participation is treated as implicit positive feedback and does not necessarily indicate satisfaction or preference.
* The random split does not measure future-event prediction over time.
* The event-centred sample is not representative of the complete Meetup network.
* The group-content model has limited descriptive information.
* The Gradio prototype uses precomputed recommendation outputs rather than a live event-discovery service.

### Future improvements

1. Enrich the event catalogue with verified event titles, categories, descriptions and geographical information where reliable sources and appropriate permissions are available.
2. Develop a richer content-based recommender using event descriptions, categories and other metadata.
3. Incorporate geographical distance and user location preferences when suitable data is available.
4. Evaluate temporal recommendation performance using timestamped interaction data.
5. Explore more advanced hybrid recommendation methods and tune their weighting using validation results.
6. Deploy the prototype as a web application connected to a recommendation-serving backend.

## 10\. Reproducibility and Academic Integrity

The pipeline is designed to be reproducible using the supplied scripts and random seed.

Run the pipeline to regenerate the model comparison and sample recommendation CSV files. Report the results produced by your own experiment and explain the algorithms, metrics, sampling choices and limitations during the project defence.

The repository does not include fabricated event names, locations or interaction records. Any future dataset enrichment should be documented with its source and collection methodology.

**Course:** DSA 4060XA  
**Institution:** USIU-Africa  
**Student Name:** Abdirisak Hussein
**Student ID:** 668776
**Project:** Option 25 — Event Recommender System

