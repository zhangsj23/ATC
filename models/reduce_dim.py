import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from train.ph_config_deploy import *


def pca_embeddings(features, embedding_len):
    pca = PCA(n_components=embedding_len, random_state=seed)
    node_embeddings = pca.fit_transform(features)
    return node_embeddings



def df_reduce_dim_by_pca(df, features_start):
    last_cols = df.iloc[:, features_start:]
    pca_result = pca_embeddings(last_cols, kmeans_ph_addr_features_concatX_reduce_dim_dim)
    pca_df = pd.DataFrame(pca_result, columns=[f"PCA{i+1}" for i in range(kmeans_ph_addr_features_concatX_reduce_dim_dim)])
    df_pca = pd.concat([df.iloc[:, :features_start], pca_df], axis=1)
    return df_pca