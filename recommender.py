"""Content-based movie recommender (TF-IDF + cosine similarity)."""
import difflib
import sys

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

DATA_PATH = "data/movies.csv"
MODEL_PATH = "outputs/model.joblib"


def load_and_clean(path=DATA_PATH):
    df = pd.read_csv(path)
    for col in ["title", "genre", "overview"]:
        df[col] = df[col].fillna("").str.strip()
    # Drop rows with missing values, then duplicates
    df = df[(df["title"] != "") & (df["genre"] != "") & (df["overview"] != "")]
    df = df.dropna(subset=["rating", "release_year"])
    df = df.drop_duplicates("movie_id").drop_duplicates(["title", "release_year"])
    df = df.assign(genres=df["genre"].str.split("|"),
                   release_year=df["release_year"].astype(int))
    cols = ["movie_id", "title", "genres", "overview", "rating", "release_year"]
    return df[cols].reset_index(drop=True)


def build_model(df, use_genres=True):
    text = df["overview"]
    if use_genres:
        # "Science Fiction" -> "ScienceFiction" so it stays one token
        tags = df["genres"].apply(lambda g: " ".join(x.replace(" ", "") for x in g))
        text = text + " " + tags + " " + tags
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                 min_df=2, max_features=30000)
    return vectorizer, vectorizer.fit_transform(text)


def recommend(title, df, matrix, n=5):
    """Return (table, message). table is None if the title is unavailable."""
    key = title.strip().casefold()
    titles = df["title"].str.casefold()
    matches = df.index[titles == key]
    if len(matches) == 0:
        close = difflib.get_close_matches(key, titles.tolist(), n=3, cutoff=0.6)
        names = [df.loc[titles == c, "title"].iloc[0] for c in close]
        hint = f" Did you mean: {', '.join(names)}?" if names else ""
        return None, f"'{title}' is not in the dataset.{hint}"
    i = matches[0]
    scores = pd.Series(linear_kernel(matrix[i], matrix).ravel(), index=df.index)
    scores = scores[titles != key]  # never recommend the entered movie
    top = scores.sort_values(ascending=False, kind="stable").head(n)
    table = df.loc[top.index, ["movie_id", "title", "genres", "rating", "release_year"]].copy()
    table["similarity"] = top.round(3)
    table["genres"] = table["genres"].str.join(", ")
    message = f"Movies similar to '{df.at[i, 'title']}' ({df.at[i, 'release_year']}):"
    return table.reset_index(drop=True), message


def main():
    df = load_and_clean()
    _, matrix = build_model(df)
    if len(sys.argv) > 1:
        queries = [" ".join(sys.argv[1:])]
    else:
        queries = iter(lambda: input("\nMovie title (blank to quit): ").strip(), "")
    for q in queries:
        table, message = recommend(q, df, matrix)
        print(message)
        if table is not None:
            print(table.to_string(index=False))


if __name__ == "__main__":
    main()
