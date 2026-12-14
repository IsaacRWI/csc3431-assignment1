import pandas as pd
genes = pd.read_csv("p_putida_gene_info.csv")
print(genes.columns)

chosen_genes = [
    "PP_1808",
    "PP_2595",
    "PP_3712",
    "PP_3713",
    "PP_4701",
    "PP_1388",
    "PP_2935",
    "PP_4553",
    "PP_4556",
    "PP_4563",
    "PP_1999",
    "PP_1362"
]

gene_annotations = genes[
    genes["gene_id"].isin(chosen_genes)
][["gene_id", "gene_name", "gene_product", "cog"]]

gene_annotations = gene_annotations.sort_values("gene_id")

print(gene_annotations.to_string(index=False))