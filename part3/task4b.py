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


train_idx, test_idx = next(  # separating training and testing
    outer_cv.split(x, y, groups)
)

x_train = x.iloc[train_idx]
y_train = np.asarray(y)[train_idx]

x_test = x.iloc[test_idx]
y_test = np.asarray(y)[test_idx]


anova_svm = Pipeline([
    ("scaler", StandardScaler()),
    ("feature_selection", SelectKBest(score_func=f_classif, k=15)),
    ("classifier", SVC(class_weight="balanced"))
])
print("anova done")

l1_svm = Pipeline([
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
    ("classifier", SVC(class_weight="balanced"))
])


svm_all = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", SVC(class_weight="balanced"))
])
#print(anova_rf)
# print(l1_rf)


# nested cross validation testing for the classifiiers
outer_splits = list(outer_cv.split(x, y, groups))  # 3 outer folds and 2 inner folds

anova_svm_param_grid = {
    "feature_selection__k": [10, 15],
    "classifier__C": [0.1, 1, 10],
    "classifier__kernel": ["linear", "rbf"]
}

l1_svm_param_grid = {
    "feature_selection__estimator__alpha": [10.0, 1.0, 0.1],
    "classifier__C": [0.1, 1, 10],
    "classifier__kernel": ["linear", "rbf"]
}

rf_all_param_grid = {
    "classifier__max_depth": [10, None],
    "classifier__min_samples_leaf": [1, 2]
}

svm_all_param_grid = {
    "classifier__C": [0.1, 1, 10],
    "classifier__kernel": ["linear", "rbf"]
}

scoring = "f1_macro"  # select highest f1macro

"""
# anova cross validation tests with random forest
l1_svm_results = []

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

    # Tune ANOVA + SVM using inner CV
    search = GridSearchCV(
        estimator=l1_svm,
        param_grid=l1_svm_param_grid,
        scoring=scoring,
        cv=inner_splits,
        n_jobs=-1
    )

    search.fit(X_train, y_train)

    # Evaluate on untouched outer test data
    predictions = search.predict(X_test)

    l1_svm_results.append({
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

# Save results after all folds
l1_svm_results_df = pd.DataFrame(l1_svm_results)
l1_svm_results_df.to_csv("l1_svm_results.csv", index=False)

print(l1_svm_results_df)

print("\nMean performance:")
print(l1_svm_results_df[
    ["accuracy", "balanced_accuracy", "precision_macro",
     "recall_macro", "f1_macro"]
].mean())

# random forrest with no feature selection
"""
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


#svm with no feature selection
"""
svm_all_results = []

for fold, (train_idx, test_idx) in enumerate(outer_splits, 1):

    print(f"\nOuter fold {fold}")

    X_train = x.iloc[train_idx]
    y_train = np.asarray(y)[train_idx]
    X_test = x.iloc[test_idx]
    y_test = np.asarray(y)[test_idx]
    groups_train = groups.iloc[train_idx]

    inner_cv = StratifiedGroupKFold(
        n_splits=2,
        shuffle=True,
        random_state=42
    )

    inner_splits = list(
        inner_cv.split(X_train, y_train, groups_train)
    )

    search = GridSearchCV(
        estimator=svm_all,
        param_grid=svm_all_param_grid,
        scoring=scoring,
        cv=inner_splits,
        n_jobs=-1
    )

    search.fit(X_train, y_train)

    predictions = search.predict(X_test)

    svm_all_results.append({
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

# Save results
svm_all_results_df = pd.DataFrame(svm_all_results)
svm_all_results_df.to_csv("svm_all_results.csv", index=False)

print(svm_all_results_df)

print("\nMean performance:")
print(svm_all_results_df[
    ["accuracy", "balanced_accuracy", "precision_macro",
     "recall_macro", "f1_macro"]
].mean())
"""