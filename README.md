# AIML-05: Movie Recommendation System
Suggests five movies similar to a title you enter, using TF-IDF and cosine similarity.

## Dataset
`data/movies.csv` is **synthetic**: made by `generate_dataset.py`. Titles, plots and ratings are invented. See `data/SOURCE.md`.

## Run
    pip install -r requirements.txt
    python generate_dataset.py         # optional: recreate the data
    python train.py                     # evaluation, model, graphs in outputs/
    python recommender.py "Broken Mirror"      # one query
    python recommender.py               # interactive
    jupyter notebook movie_recommender.ipynb

## Preprocessing
1. Split the genre column into a list.
2. Remove rows with missing values.
3. Remove duplicate IDs and duplicate title + year pairs.
4. Join genre names into single tokens and add them (twice, for weight) to the overview.
5. TF-IDF with English stop words, unigrams and bigrams.

## Evaluation
There are no user ratings per viewer, so genre precision@5 is used as a proxy and compared with random picks and an overview-only model. Results: `outputs/evaluation.txt`.

## Limitations
The data is synthetic and built from templates, so scores are far higher than real data would give and do not measure real-world quality.
Content only: no user preferences. Ratings are shown but not used for ranking. Remakes sharing a title resolve to the first match.

## Screenshots
Add `screenshots/demo.png` after running, then link it here.
