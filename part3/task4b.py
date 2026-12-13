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
ex_pca = pca.fit_transform(ex_scaled)

explained_variance = pca.explained_variance_ratio_



pca_80 = PCA(n_components=0.8)
ex_pca_80 = pca_80.fit_transform(ex_scaled)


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

x = expression.T
y = baseline_labels

groups = (
    samples["project_name"].astype(str)
    + "_"
    + samples["condition"].astype(str)
)

outer_cv = StratifiedGroupKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

# cross validation to check for conditions being in both training and testign
"""for fold, (train_idx, test_idx) in enumerate(
    outer_cv.split(x, y, groups), start=1
):
    print(f"\nFold {fold}")

    print("Train samples:", len(train_idx))
    print("Test samples:", len(test_idx))

    print("Train clusters:",
          np.bincount(np.asarray(y)[train_idx], minlength=4))

    print("Test clusters:",
          np.bincount(np.asarray(y)[test_idx], minlength=4))

    train_groups = set(groups.iloc[train_idx])
    test_groups = set(groups.iloc[test_idx])

    print("Groups overlapping:",
          len(train_groups.intersection(test_groups)))"""

# anova selector
anova_selector = SelectKBest(
    score_func=f_classif,
    k=15  # for the 15 at most bio markers
)

train_idx, test_idx = next(  # separating training and testing
    outer_cv.split(x, y, groups)
)

x_train = x.iloc[train_idx]
y_train = np.asarray(y)[train_idx]

x_test = x.iloc[test_idx]
y_test = np.asarray(y)[test_idx]

anova_selector.fit(x_train, y_train)

selected_genes = x.columns[anova_selector.get_support()]
"""
print("Number of selected genes:", len(selected_genes))
print(selected_genes.tolist())

selected_gene_info = genes[
    genes["gene_id"].isin(selected_genes)
]

print(
    selected_gene_info[
        ["gene_id", "gene_name", "gene_product"]
    ].to_string(index=False)
)
"""

"""
l1_selector = SelectFromModel(
    LogisticRegression(
        solver="saga",
        l1_ratio=1.0,
        C=0.1,
        max_iter=5000,
        random_state=42
    ),
    max_features=15
)
l1_selector.fit(x_train, y_train)

l1_selected_genes = x.columns[l1_selector.get_support()]

print("Number of selected genes:", len(l1_selected_genes))
print(l1_selected_genes.tolist())

l1_gene_info = genes[
    genes["gene_id"].isin(l1_selected_genes)
]

print(
    l1_gene_info[
        ["gene_id", "gene_name", "gene_product"]
    ].to_string(index=False)
)
"""
rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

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
print("anova done")

l1_rf = Pipeline([
    ("scaler", StandardScaler()),
    ("feature_selection", SelectFromModel(
        LogisticRegression(
            solver="saga",
            l1_ratio=1.0,
            alpha=10.0,
            max_iter=5000,
            random_state=42
        ),
        max_features=15
    )),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ))
])

rf_all = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ))
])

#print(anova_rf)
# print(l1_rf)


# nested cross validation testing for the classifiiers
outer_splits = list(outer_cv.split(x, y, groups))  # 3 outer folds and 2 inner folds
"""
inner_cv = StratifiedGroupKFold(
    n_splits=2,
    shuffle=True,
    random_state=42
)

train_idx, test_idx = outer_splits[0]

X_outer_train = x.iloc[train_idx]
y_outer_train = np.asarray(y)[train_idx]
groups_outer_train = groups.iloc[train_idx]

inner_splits = list(
    inner_cv.split(X_outer_train, y_outer_train, groups_outer_train)
)
"""
anova_param_grid = {
    "feature_selection__k": [10, 15],
    "classifier__max_depth": [10, None],
    "classifier__min_samples_leaf": [1, 2]
}

l1_param_grid = {
    "feature_selection__estimator__alpha": [10.0, 1.0, 0.1],
    "classifier__max_depth": [10, None],
    "classifier__min_samples_leaf": [1, 2]
}


rf_all_param_grid = {
    "classifier__max_depth": [10, None],
    "classifier__min_samples_leaf": [1, 2]
}

scoring = "f1_macro"  # select highest f1macro


# anova cross validation tests with random forest
"""
anova_results = []

for fold, (train_idx, test_idx) in enumerate(outer_splits, 1):

    print(f"\nOuter fold {fold}")

    # Split outer training and test data
    X_train = x.iloc[train_idx]
    y_train = np.asarray(y)[train_idx]
    X_test = x.iloc[test_idx]
    y_test = np.asarray(y)[test_idx]
    groups_train = groups.iloc[train_idx]

    # Create inner grouped CV splits
    inner_cv = StratifiedGroupKFold(
        n_splits=2,
        shuffle=True,
        random_state=42
    )

    inner_splits = list(
        inner_cv.split(X_train, y_train, groups_train)
    )

    # Tune the pipeline using inner CV
    search = GridSearchCV(
        estimator=anova_rf,
        param_grid=anova_param_grid,
        scoring=scoring,
        cv=inner_splits,
        n_jobs=-1
    )

    search.fit(X_train, y_train)

    # Evaluate the best model on the outer test set
    predictions = search.predict(X_test)

    # Store results
    anova_results.append({
        "fold": fold,
        "accuracy": accuracy_score(y_test, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
        "precision_macro": precision_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "best_params": search.best_params_
    })

    print("Best parameters:", search.best_params_)
    print("Macro F1:", f1_score(
        y_test, predictions, average="macro", zero_division=0
    ))

    anova_results_df = pd.DataFrame(anova_results)

    print(anova_results_df)
    print("\nMean scores:")
    print(anova_results_df[
              ["accuracy", "balanced_accuracy", "precision_macro",
               "recall_macro", "f1_macro"]
          ].mean())



# l1 cross validation test with random forest
l1_results = []

for fold, (train_idx, test_idx) in enumerate(outer_splits, 1):

    print(f"\nOuter fold {fold}")

    # Split outer training and test data
    X_train = x.iloc[train_idx]
    y_train = np.asarray(y)[train_idx]
    X_test = x.iloc[test_idx]
    y_test = np.asarray(y)[test_idx]
    groups_train = groups.iloc[train_idx]

    # Create inner grouped CV splits
    inner_cv = StratifiedGroupKFold(
        n_splits=2,
        shuffle=True,
        random_state=42
    )

    inner_splits = list(
        inner_cv.split(X_train, y_train, groups_train)
    )

    # Tune the L1 pipeline using inner CV
    search = GridSearchCV(
        estimator=l1_rf,
        param_grid=l1_param_grid,
        scoring=scoring,
        cv=inner_splits,
        n_jobs=-1
    )

    search.fit(X_train, y_train)

    # Evaluate on the untouched outer test set
    predictions = search.predict(X_test)

    # Store results
    l1_results.append({
        "fold": fold,
        "accuracy": accuracy_score(y_test, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
        "precision_macro": precision_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "best_params": search.best_params_
    })

    print("Best parameters:", search.best_params_)
    print("Macro F1:", f1_score(
        y_test, predictions, average="macro", zero_division=0
    ))

    l1_results_df = pd.DataFrame(l1_results)

    comparison = pd.concat([
        anova_results_df.assign(method="ANOVA + RF"),
        l1_results_df.assign(method="L1 + RF")
    ])

    metrics = [
        "accuracy",
        "balanced_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro"
    ]

    print(comparison[["fold", "method"] + metrics])

    print("\nMean performance:")
    print(comparison.groupby("method")[metrics].mean().round(4))
"""

# random forrest with no feature selection
"""
rf_all_results = []

for fold, (train_idx, test_idx) in enumerate(outer_splits, 1):

    print(f"\nOuter fold {fold}")

    # Split outer training and test data
    X_train = x.iloc[train_idx]
    y_train = np.asarray(y)[train_idx]
    X_test = x.iloc[test_idx]
    y_test = np.asarray(y)[test_idx]
    groups_train = groups.iloc[train_idx]

    # Create inner grouped CV splits
    inner_cv = StratifiedGroupKFold(
        n_splits=2,
        shuffle=True,
        random_state=42
    )

    inner_splits = list(
        inner_cv.split(X_train, y_train, groups_train)
    )

    # Tune Random Forest using inner CV
    search = GridSearchCV(
        estimator=rf_all,
        param_grid=rf_all_param_grid,
        scoring=scoring,
        cv=inner_splits,
        n_jobs=-1
    )

    search.fit(X_train, y_train)

    # Evaluate on untouched outer test data
    predictions = search.predict(X_test)

    rf_all_results.append({
        "fold": fold,
        "accuracy": accuracy_score(y_test, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
        "precision_macro": precision_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "best_params": search.best_params_
    })

    print("Best parameters:", search.best_params_)
    print("Macro F1:", f1_score(
        y_test, predictions, average="macro", zero_division=0
    ))

rf_all_results_df = pd.DataFrame(rf_all_results)

rf_all_results_df.to_csv("rf_all_results.csv", index=False)

print(rf_all_results_df)
print("\nMean performance:")
print(rf_all_results_df[
        ["accuracy", "balanced_accuracy", "precision_macro",
        "recall_macro", "f1_macro"]
        ].mean())
"""
