# -*- coding: utf-8 -*-


import numpy as np
import networkx as nx
from sklearn.decomposition import NMF
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix, coo_matrix
from scipy.sparse.csgraph import laplacian

from models.kmeans import kmeans_sk
from train.ph_config_deploy import *
from utils.common_utils import scaler_data
from utils.dataset_utils import get_addrs_feature_class_concat_tx, get_addrs_feature_class, read_path_csv


def NMF3_attrs_structs_kmeans():
    attributes_array, mapped_edges, addresses_list, classes_list = attribute_structure_features()
    structures = structure_features_sp(mapped_edges, len(attributes_array))

    print("=" * 30 + "NMF start!" + "=" * 30)
    attributes_embeddings_array = NMF_embeddings(attributes_array, NMF_embedding_len_all)
    structures_embeddings_array = NMF_embeddings(structures, NMF_embedding_len_all)
    embeddings_array = NMF_embeddings(np.hstack([attributes_embeddings_array, structures_embeddings_array]), NMF_embedding_len_all)

    print("=" * 30 + "kmeans start!" + "=" * 30)
    labels = kmeans_sk(embeddings_array, NMF_n_clusters)
    return attributes_array, addresses_list, addresses_list, labels


def NMF3_kmeans_addr():
    attributes_array, addresses_list, addresses_list, labels = NMF3_attrs_structs_kmeans()
    # print("=" * 30 + "根据Labels划分features，为ph做准备 start!" + "=" * 30)
    # print("=" * 30 + "ph获取dgms start!" + "=" * 30)



def NMF_embeddings(features, embedding_len):
    nmf = NMF(n_components=embedding_len, random_state=seed)
    node_embeddings = nmf.fit_transform(features)
    return node_embeddings


def structure_features_sp(edges, num_nodes):
    data = np.ones(len(edges))
    adj_matrix = csr_matrix((data, (edges[:, 0], edges[:, 1])), shape=(num_nodes, num_nodes))
    print(adj_matrix)

    # degrees = np.asarray(adj_matrix.sum(axis=1)).squeeze()
    # degree_matrix = csr_matrix(np.diag(degrees))

    laplacian_matrix = laplacian(adj_matrix, normed=True)
    print(laplacian_matrix)
    print(type(laplacian_matrix))
    return laplacian_matrix.tocsr()


def attribute_structure_features():
    attributes_df, features_start = get_addrs_feature_class_concat_tx() if attr_features_type.endswith("concatTx") else get_addrs_feature_class()

    attributes = attributes_df.iloc[:, features_start:]
    attributes = scaler_data(np.array(attributes))

    attributes_df = attributes_df.iloc[:, :features_start]

    addresses = list(attributes_df["address"])
    mapped_edges = reset_addr_edges_index(addresses)

    return attributes, mapped_edges, addresses, list(attributes_df["addr_class"])


def reset_addr_edges_index(addresses):
    node_index = {node_id: idx for idx, node_id in enumerate(addresses)}
    AddrAddr_array = np.array(read_path_csv(dataset_name, "AddrAddr_edgelist"))
    mapped_edges = np.array([[node_index[edge[0]], node_index[edge[1]]] for edge in AddrAddr_array])
    return mapped_edges





