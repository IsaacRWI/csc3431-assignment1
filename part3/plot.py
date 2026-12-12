import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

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

condition_groups = samples.groupby(
    ["project_name", "condition"]
).size()

print("Unique project-condition combinations:", len(condition_groups))

print(condition_groups.sort_values(ascending=False).head(20))

plt.figure(figsize=(12, 8))

for project in samples["project_name"].unique():
    mask = samples["project_name"] == project

    plt.scatter(
        ex_pca[mask, 0],
        ex_pca[mask, 1],
        label=project,
        alpha=0.7
    )

plt.xlabel("PC1 (26.75%)")
plt.ylabel("PC2 (11.09%)")
plt.title("PCA coloured by experimental project")
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()
plt.show()

