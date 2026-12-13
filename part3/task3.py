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


km = KMeans(n_clusters=4, random_state=42, n_init=20)
baseline_labels = km.fit_predict(ex_pca_80)

baseline_km = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=20
)


clustered_samples = samples.copy()
clustered_samples["cluster"] = baseline_labels
"""
for cluster in sorted(clustered_samples["cluster"].unique()):

    print(f"\nCluster {cluster}")

    project_counts = (
        clustered_samples[
            clustered_samples["cluster"] == cluster
        ]["project_name"]
        .value_counts()
    )

    # print(project_counts.head(10))"""

'''for cluster in sorted(clustered_samples["cluster"].unique()):

    print(f"\nCluster {cluster}")

    condition_counts = (
        clustered_samples[
            clustered_samples["cluster"] == cluster
        ]["condition"]
        .value_counts()
    )'''

    #print(condition_counts.head(10))


# print(genes.columns)
# print(genes.head())
# print(genes.columns.tolist())
# print(genes.head().to_string())
for cluster in sorted(np.unique(baseline_labels)):

    cluster_samples = ex_scaled.iloc[baseline_labels == cluster]
    other_samples = ex_scaled.iloc[baseline_labels != cluster]

    cluster_mean = cluster_samples.mean()
    other_mean = other_samples.mean()

    difference = cluster_mean - other_mean

    top_genes = difference.sort_values(ascending=False).head(10)

    result = genes.set_index("gene_id").loc[top_genes.index].copy()
    result["expression_difference"] = top_genes

    print(f"\n{'='*60}")
    print(f"CLUSTER {cluster} — TOP 10 CHARACTERISTIC GENES")
    print(f"{'='*60}")

    print(result[
        ["gene_name", "gene_product", "cog", "expression_difference"]
    ].to_string())

replicate_check = pd.crosstab(
    [clustered_samples["project_name"],
     clustered_samples["condition"]],
    clustered_samples["cluster"]
)


split_replicates = replicate_check[
    (replicate_check > 0).sum(axis=1) > 1
]

print(split_replicates.to_string())