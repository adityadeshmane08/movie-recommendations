"""Train, evaluate, save the model and draw graphs."""
import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics.pairwise import linear_kernel

from recommender import MODEL_PATH, build_model, load_and_clean


def genre_precision(df, matrix, sample=500, k=5):
    """Share of top-k results with at least 2 genres (or all, if one) in common."""
    rng = np.random.default_rng(42)
    genres = [set(g) for g in df["genres"]]
    hits, random_hits = [], []
    for i in rng.choice(len(df), min(sample, len(df)), replace=False):
        others = np.delete(np.arange(len(df)), i)
        scores = linear_kernel(matrix[i], matrix).ravel()[others]
        top = others[np.argsort(-scores, kind="stable")[:k]]
        need = min(2, len(genres[i]))
        hits += [len(genres[i] & genres[j]) >= need for j in top]
        random_hits += [len(genres[i] & genres[j]) >= need
                        for j in rng.choice(others, k, replace=False)]
    return float(np.mean(hits)), float(np.mean(random_hits))


def save_plot(name):
    plt.tight_layout()
    plt.savefig(f"outputs/{name}.png", dpi=150)
    plt.close()


def main():
    df = load_and_clean()
    assert len(df) >= 500, "Need at least 500 clean records"
    vectorizer, matrix = build_model(df)
    _, overview_only = build_model(df, use_genres=False)
    full, random_score = genre_precision(df, matrix)
    text_only, _ = genre_precision(df, overview_only)
    report = (f"Records: {len(df)}\nTF-IDF shape: {matrix.shape}\n"
              f"Genre precision@5 (random): {random_score:.3f}\n"
              f"Genre precision@5 (overview only): {text_only:.3f}\n"
              f"Genre precision@5 (overview + genres): {full:.3f}\n"
              "Note: the last model uses genres as input, so its score is optimistic.\n")
    print(report)
    with open("outputs/evaluation.txt", "w") as f:
        f.write(report)
    joblib.dump({"vectorizer": vectorizer, "matrix": matrix, "movies": df}, MODEL_PATH)

    df["genres"].explode().value_counts().plot.barh(title="Movies per genre")
    save_plot("genres")
    df["rating"].plot.hist(bins=20, title="Rating distribution")
    save_plot("ratings")
    df["release_year"].plot.hist(bins=30, title="Release years")
    save_plot("years")
    plt.bar(["Random", "Overview", "Overview + genres"], [random_score, text_only, full])
    plt.title("Genre precision@5")
    save_plot("evaluation")


if __name__ == "__main__":
    main()
