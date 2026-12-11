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
print(ex.shape)
samples = samples.set_index("unique_identifier")
samples = samples.loc[ex.index]
print(samples.shape)

groups = (
    samples["project_name"].astype(str)
    + "_" +
    samples["condition"].astype(str)
)


