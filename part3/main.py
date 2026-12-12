import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics import adjusted_rand_score
from sklearn.cluster import AgglomerativeClustering

expression = pd.read_csv("p_putida_precise321_expression.csv")
genes = pd.read_csv("p_putida_gene_info.csv")
samples = pd.read_csv("p_putida_precise321_samples.csv")
trn = pd.read_csv("p_putida_precise321_trn.csv")

expression = expression.set_index("gene_id")
ex = expression.T
# print(ex.shape)
samples = samples.set_index("unique_identifier")
samples = samples.loc[ex.index]
# print(samples.shape)

groups = (
    samples["project_name"].astype(str)   # grouping samples by project and condition so they arent split between training and testing
    + "_" +
    samples["condition"].astype(str)
)

gene_variance = ex.var(axis=0)
variance_threshold = gene_variance.quantile(0.10)

ex_filtered = ex.loc[:, gene_variance >= variance_threshold]

scaler = StandardScaler()
ex_scaled = pd.DataFrame(
    scaler.fit_transform(ex_filtered),
    index = ex_filtered.index,
    columns = ex_filtered.columns
)

# print(ex_scaled.mean().mean())
# print(ex_scaled.std().mean())

pca = PCA()
ex_pca = pca.fit_transform(ex_scaled)
# print(ex_pca.shape)

explained_variance = pca.explained_variance_ratio_

# print(explained_variance[:10])

cumulative_variance = np.cumsum(explained_variance)

# print(cumulative_variance[:10])

# print("Number of projects:", samples["project_name"].nunique())

# print(samples["project_name"].value_counts())

pca_80 = PCA(n_components=0.8)
ex_pca_80 = pca_80.fit_transform(ex_scaled)

# print(ex_pca_80.shape)
# print("Components:", pca_80.n_components)
# print("Variance retained:", pca_80.explained_variance_ratio_.sum())


# kmean clustering
inertias = []
silhouette_scores = []

K = range(2, 11)

for k in K:
    km = KMeans(n_clusters=k, random_state=42, n_init=20)

    labels = km.fit_predict(ex_pca_80)

    inertias.append(km.inertia_)
    silhouette_scores.append(silhouette_score(ex_pca_80, labels))

"""for k in [4, 10]:
    km = KMeans(n_clusters=k, random_state=42, n_init=20)
    labels = km.fit_predict(ex_pca_80)

    print(f"\nCluster sizes for k={k}:")
    print(pd.Series(labels).value_counts().sort_index())
"""

km = KMeans(n_clusters=4, random_state=42, n_init=20)
baseline_labels = km.fit_predict(ex_pca_80)
seeds = [1, 10, 20, 50, 100]
for seed in seeds:
    km = KMeans(n_clusters=4, random_state=seed, n_init=20)
    new_labels = km.fit_predict(ex_pca_80)

    ari = adjusted_rand_score(baseline_labels, new_labels)

    print(f"Seed {seed}: ARI = {ari:.4f}")

baseline_km = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=20
)
"""
baseline_labels = baseline_km.fit_predict(ex_pca_80)

resampling_scores = []

for seed in [1, 10, 20, 50, 100]:

    rng = np.random.default_rng(seed)

    # Randomly select 80% of samples
    indices = rng.choice(
        len(ex_pca_80),
        size=int(len(ex_pca_80) * 0.8),
        replace=False
    )

    # Cluster the selected samples
    km = KMeans(
        n_clusters=4,
        random_state=42,
        n_init=20
    )

    resampled_labels = km.fit_predict(ex_pca_80[indices])

    # Compare against the baseline assignments
    ari = adjusted_rand_score(
        baseline_labels[indices],
        resampled_labels
    )

    resampling_scores.append(ari)

    # print(f"Seed {seed}: ARI = {ari:.4f}")

# print("Mean resampling ARI:", np.mean(resampling_scores))"""

baseline_agg = AgglomerativeClustering(
    n_clusters=4,
    linkage="ward"
)

baseline_agg_labels = baseline_agg.fit_predict(ex_pca_80)

kmeans_silhouette = silhouette_score(
    ex_pca_80,
    baseline_labels
)

agg_silhouette = silhouette_score(
    ex_pca_80,
    baseline_agg_labels
)

print("K-Means silhouette:", kmeans_silhouette)
print("Agglomerative silhouette:", agg_silhouette)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# K-Means
axes[0].scatter(
    ex_pca[:, 0],
    ex_pca[:, 1],
    c=baseline_labels,
    cmap="tab10",
    s=35,
    alpha=0.8
)
axes[0].set_title("K-Means Clustering (k=4)")
axes[0].set_xlabel("PC1")
axes[0].set_ylabel("PC2")

# Agglomerative
axes[1].scatter(
    ex_pca[:, 0],
    ex_pca[:, 1],
    c=baseline_agg_labels,
    cmap="tab10",
    s=35,
    alpha=0.8
)

axes[1].set_title("Agglomerative Clustering (k=4)")
axes[1].set_xlabel("PC1")
axes[1].set_ylabel("PC2")

plt.tight_layout()
plt.show()