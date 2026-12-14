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
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_selection import SelectKBest, f_classif, SelectFromModel   # higher f score more difference
from sklearn.linear_model import LogisticRegression

from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.model_selection import GridSearchCV

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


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

pca = PCA()


pca_80 = PCA(n_components=0.8)
ex_pca_80 = pca_80.fit_transform(ex_scaled)



km = KMeans(n_clusters=4, random_state=42, n_init=20)
baseline_labels = km.fit_predict(ex_pca_80)

baseline_km = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=20
)



x = expression.T
y = baseline_labels


outer_cv = StratifiedGroupKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

outer_splits = list(outer_cv.split(x, y, groups))


anova_rf = Pipeline([
    ("scaler", StandardScaler()),

    ("feature_selection", SelectKBest(
        score_func=f_classif,
        k=15
    )),

    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ))
])



anova_rf_param_grid = {
    "feature_selection__k": [10, 15],
    "classifier__max_depth": [10, None],
    "classifier__min_samples_leaf": [1, 2]
}

anova_rf_results = []

# Store selected genes from each outer fold
anova_selected_genes = {}


for fold, (train_idx, test_idx) in enumerate(outer_splits, 1):

    print(f"\n{'=' * 40}")
    print(f"OUTER FOLD {fold}")
    print(f"{'=' * 40}")

    # Split outer training and test data
    X_train = x.iloc[train_idx]
    y_train = y[train_idx]

    X_test = x.iloc[test_idx]
    y_test = y[test_idx]

    groups_train = groups.iloc[train_idx]

    # Inner grouped cross-validation
    inner_cv = StratifiedGroupKFold(
        n_splits=2,
        shuffle=True,
        random_state=42
    )

    inner_splits = list(
        inner_cv.split(X_train, y_train, groups_train)
    )


    grid = GridSearchCV(
        estimator=anova_rf,
        param_grid=anova_rf_param_grid,
        cv=inner_splits,
        scoring="f1_macro",
        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    # Best fitted model
    best_model = grid.best_estimator_


    y_pred = best_model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    balanced_acc = balanced_accuracy_score(
        y_test, y_pred
    )

    precision = precision_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    anova_rf_results.append({
        "fold": fold,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_acc,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "best_params": grid.best_params_
    })

    print("Accuracy:", accuracy)
    print("Balanced accuracy:", balanced_acc)
    print("Macro F1:", f1)
    print("Best parameters:", grid.best_params_)



    selector = best_model.named_steps["feature_selection"]

    selected_genes = X_train.columns[
        selector.get_support()
    ].tolist()

    anova_selected_genes[fold] = selected_genes

    print(f"\nSelected genes ({len(selected_genes)}):")

    for gene in selected_genes:
        print(gene)

results_df = pd.DataFrame(anova_rf_results)

results_df.to_csv(
    "anova_rf_results.csv",
    index=False
)

print("\nMean performance:")

print(
    results_df[
        [
            "accuracy",
            "balanced_accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro"
        ]
    ].mean().round(4)
)

gene_frequency = {}

for genes_selected in anova_selected_genes.values():

    for gene in genes_selected:

        gene_frequency[gene] = (
            gene_frequency.get(gene, 0) + 1
        )


gene_frequency_df = pd.DataFrame(
    gene_frequency.items(),
    columns=["gene_id", "selection_count"]
)

gene_frequency_df = gene_frequency_df.sort_values(
    by="selection_count",
    ascending=False
)

print("\nGene selection frequency:")
print(gene_frequency_df.to_string(index=False))

# Save selection frequency
gene_frequency_df.to_csv(
    "anova_gene_frequency.csv",
    index=False
)

# Save individual fold selections
fold_gene_rows = []

for fold, genes_selected in anova_selected_genes.items():

    for gene in genes_selected:

        fold_gene_rows.append({
            "fold": fold,
            "gene_id": gene
        })


fold_genes_df = pd.DataFrame(fold_gene_rows)

fold_genes_df.to_csv(
    "anova_genes_by_fold.csv",
    index=False
)

print("\nFiles saved:")
print("anova_rf_results.csv")
print("anova_gene_frequency.csv")
print("anova_genes_by_fold.csv")