# -*- coding: utf-8 -*-



import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from train.ph_config_deploy import kmeans_del_class3, kmeans_tx_only_npz_path
from utils.config_utils import get_config_option
from utils.criterion_utils import get_indicators
from utils.dataset_utils import get_txs_feature_class
from utils.file_utils import absolute_path


def kmeans_sk(X, n_clusters):
    seed = int(get_config_option("model", "all", "seed"))
    kmeans = KMeans(n_clusters=n_clusters, random_state=seed)
    labels = kmeans.fit_predict(X)
    return labels


def kmeans_sk_PCA_plot(X, n_clusters):
    seed = int(get_config_option("model", "all", "seed"))
    kmeans = KMeans(n_clusters=n_clusters, random_state=seed)
    kmeans.fit(X)
    labels = kmeans.labels_
    # pca = PCA(n_components=2, random_state=seed)
    # X_reduced = pca.fit_transform(X)

    # plt.figure(figsize=(10, 8))
    # for i in range(n_clusters):
    #     plt.scatter(X_reduced[labels == i, 0], X_reduced[labels == i, 1], label=f'Cluster {i}')
    # plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], s=100, c='red', label='Centroids')
    # plt.title('KMeans Clustering (with PCA)')
    # plt.xlabel('PCA Component 1')
    # plt.ylabel('PCA Component 2')
    # plt.legend()
    # plt.show()
    return labels


def evaluate_kmeans(features_df, txId_df, classes_df, n_clusters):
    # features_df, txId_df, classes_df = get_txs_feature_class()
    txId_array = np.array(txId_df["txId"])
    classes_array = np.array(classes_df["class"])
    if kmeans_del_class3.startswith("bT"):
        after_del3_indexs = classes_array != 3
        classes_array = classes_array[after_del3_indexs]
        txId_array = txId_array[after_del3_indexs]
        labels = kmeans_sk_PCA_plot(np.array(features_df)[after_del3_indexs], n_clusters)  # <class 'numpy.ndarray'>
    else:
        labels = kmeans_sk_PCA_plot(np.array(features_df), n_clusters)  # <class 'numpy.ndarray'>
    kmeans_tx_only_npz_path = absolute_path(get_config_option("path", "elliptic++", "kmeans_tx_only_npz").format(
        n_clusters=n_clusters, kmeans_del_class3=kmeans_del_class3))
    np.savez(kmeans_tx_only_npz_path, txId_array=txId_array, classes_array=classes_array, pred_classes_array=labels)


if __name__ == '__main__':
    # kmeans_sk(X, n_clusters)
    features_df, txId_df, classes_df = get_txs_feature_class()
    evaluate_kmeans(features_df, txId_df, classes_df, n_clusters=1000)




