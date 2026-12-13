import pandas as pd

anova_rf_df = pd.read_csv("cross validation results/anova_rf_results.csv")
l1_rf_df = pd.read_csv("cross validation results/l1_rf_results.csv")
rf_all_df = pd.read_csv("cross validation results/rf_all_results.csv")

anova_svm_df = pd.read_csv("cross validation results/anova_svm_results.csv")
l1_svm_df = pd.read_csv("cross validation results/l1_svm_results.csv")
svm_all_df = pd.read_csv("cross validation results/svm_all_results.csv")

comparison = pd.concat([
    anova_rf_df.assign(method="ANOVA + RF"),
    l1_rf_df.assign(method="L1 + RF"),
    rf_all_df.assign(method="RF (all genes)"),
    anova_svm_df.assign(method="ANOVA + SVM"),
    l1_svm_df.assign(method="L1 + SVM"),
    svm_all_df.assign(method="SVM (all genes)")
], ignore_index=True)

metrics = [
    "accuracy",
    "balanced_accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro"
]

summary = comparison.groupby("method")[[
    "accuracy",
    "balanced_accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro"
]].mean()

print(summary.round(4).to_string())