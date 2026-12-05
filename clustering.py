"""K-means clustering baseline for the mice protein dataset.

Run from the repository root with: python clustering.py
"""

import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

from commun import RANDOM_SEED, get_features, load_data, make_preprocessor


def run_clustering(df, n_clusters=8):
    """Impute and scale all protein measurements, then fit K-means."""
    X = get_features(df)
    # There is no held-out prediction set in clustering, so full-data preprocessing is valid.
    X_scaled = make_preprocessor().fit_transform(X)
    model = KMeans(n_clusters=n_clusters, random_state=RANDOM_SEED, n_init=20)
    labels = model.fit_predict(X_scaled)
    return model, X_scaled, labels


def save_pca_plot(X_scaled, labels, output_path="clustering_pca.png"):
    """Save a two-dimensional PCA picture to make the clusters easy to inspect."""
    points = PCA(n_components=2, random_state=RANDOM_SEED).fit_transform(X_scaled)
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(points[:, 0], points[:, 1], c=labels, cmap="tab10", alpha=0.75)
    plt.xlabel("Principal component 1")
    plt.ylabel("Principal component 2")
    plt.title("K-means clusters shown in two PCA dimensions")
    plt.colorbar(scatter, label="Cluster")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main():
    df = load_data()
    _, X_scaled, labels = run_clustering(df)
    ari = adjusted_rand_score(df["class"], labels)
    silhouette = silhouette_score(X_scaled, labels)
    print("K-means baseline (k=8)")
    print(f"  ARI: {ari:.4f}")
    print(f"  Silhouette: {silhouette:.4f}")
    save_pca_plot(X_scaled, labels)
    print("  Saved: clustering_pca.png")


if __name__ == "__main__":
    main()
