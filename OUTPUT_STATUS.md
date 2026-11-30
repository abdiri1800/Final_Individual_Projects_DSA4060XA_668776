# Execution status

The source code, documentation, notebook workflow and Streamlit interface have been adapted from the Kaggle Hangtime schema to the Meetup EBSN edge-list schema.

**What has been validated:** the Meetup loader, event-group join, content feature builder, catalogue, popularity model and ranking evaluator were smoke-tested on a generated 12,000-edge fixture with 600 users and 600 events. This is a software test only; it is not the project dataset and none of its metrics belong in the coursework report.

**What remains to run on the actual source data:** download the three Meetup files into `data/raw/`, then run `python scripts/run_pipeline.py`. The pipeline will create the actual cleaned subset, train/validation/test split, tune models and write `results/model_comparison.csv` and `results/sample_recommendations.csv`.

The actual Meetup archives were not included in the uploaded project ZIP, and the runtime could not download GitHub directly. Therefore this deliverable intentionally does not contain fabricated real-data metrics, charts or a claimed completed evaluation.
