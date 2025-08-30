# -*- coding: utf-8 -*-

import os

from utils.config_utils import get_config, get_config_option
from utils.file_utils import absolute_path

dataset_name = "elliptic++"

# dataset,conf
dataset_config = get_config("dataset")
neg_pos_ratio = int(dataset_config[dataset_name]["neg_pos_ratio"])
# test_st = int(get_config_option("dataset", "elliptic++", "test_st"))
time_steps = int(dataset_config[dataset_name]["time_steps"])
train_test_ratio = int(dataset_config[dataset_name]["train_test_ratio"])

# model.conf
model_config = get_config("model")
seed = int(model_config["all"]["seed"])
dataloader = model_config["all"]["dataloader"]
dataloader_del_class3 = model_config['all']['dataloader_del_class3'] == "True"

tx_addr_max_num = int(model_config["ph"]["tx_addr_max_num"])
tx_addr_max_maxnum = int(model_config["ph"]["tx_addr_max_maxnum"])
n_clusters = int(model_config["ph"]["n_clusters"])
kmeans_del_class3 = model_config["ph"]["kmeans_del_class3"]

maxdim = int(model_config["ph"]["maxdim"])
addrs_of_tx = model_config["all"]["addrs_of_tx"]
addrs_of_tx += str(n_clusters) if addrs_of_tx.startswith("km") else ""
D = int(model_config["ph"]["select_D_from_maxnum"])
ph_lib_np = model_config["ph"]["ph_lib_np"]  # "gd"  # gudhi

ph_embedding_len = int(model_config["ph"]["ph_embedding_len"])
NMF_embedding_len_all = int(model_config["ph"]["NMF_embedding_len_all"])
NMF_n_clusters = int(model_config["ph"]["NMF_n_clusters"])
n_clusters = int(model_config["ph"]["n_clusters"])
attr_features_type = model_config["ph"]["attr_features_type"]

kmeans_ph_max_addrs_num = int(model_config["ph"]["kmeans_ph_max_addrs_num"])
kmeans_ph_not_del_class3_min_addrs_num = int(model_config["ph"]["kmeans_ph_not_del_class3_min_addrs_num"])

kmeans_ph_addr_features_concatX = model_config["ph"]["kmeans_ph_addr_features_concatX"]
kmeans_ph_addr_features_concatX_reduce_dim = model_config["ph"]["kmeans_ph_addr_features_concatX_reduce_dim"]
kmeans_ph_addr_features_concatX_reduce_dim_method = kmeans_ph_addr_features_concatX_reduce_dim.split("-")[0]
kmeans_ph_addr_features_concatX_reduce_dim_dim = int(kmeans_ph_addr_features_concatX_reduce_dim.split("-")[1])


##########################################
# path.conf
path_config = get_config("path")
after_kmeans_get_txs_addrs_only_npz_path = absolute_path(
    path_config[dataset_name]["after_kmeans_get_txs_addrs_only_npz"].format(
        n_clusters=n_clusters, kmeans_del_class3=kmeans_del_class3))

ph_dgms_class_npz_path = absolute_path(
    get_config_option("path", dataset_name, "ph_dgms_class_npz").format(maxdim=maxdim, num=tx_addr_max_num,
                                                                        maxnum=tx_addr_max_maxnum, ph_lib_np=ph_lib_np,
                                                                        addrs_of_tx=addrs_of_tx))

kmeans_ph_dgms_class_npz_path = absolute_path(
    get_config_option("path", dataset_name, "kmeans_ph_dgms_class_npz").format(maxdim=maxdim, num=tx_addr_max_num,
    maxnum=tx_addr_max_maxnum, ph_lib_np=ph_lib_np, addrs_of_tx=addrs_of_tx,
    kmeans_ph_not_del_class3_min_addrs_num=kmeans_ph_not_del_class3_min_addrs_num,
    kmeans_ph_max_addrs_num=kmeans_ph_max_addrs_num, kmeans_ph_addr_features_concatX=kmeans_ph_addr_features_concatX, kmeans_del_class3=kmeans_del_class3))

kmeans_tx_only_npz_path = absolute_path(get_config_option("path", dataset_name, "kmeans_tx_only_npz").format(
    n_clusters=n_clusters, kmeans_del_class3=kmeans_del_class3))

address_structure_features_NMF_path = absolute_path(path_config["elliptic++"]["address_structure_features_NMF"].format(
kmeans_ph_addr_features_concatX_reduce_dim_dim=kmeans_ph_addr_features_concatX_reduce_dim_dim
))


current_results_list = [
    seed, dataloader, addrs_of_tx, ph_lib_np, D, maxdim, tx_addr_max_num, tx_addr_max_maxnum, NMF_n_clusters,
    n_clusters, kmeans_del_class3, attr_features_type, NMF_embedding_len_all, ph_embedding_len,
    kmeans_ph_addr_features_concatX, kmeans_ph_addr_features_concatX_reduce_dim,
    kmeans_ph_max_addrs_num, kmeans_ph_not_del_class3_min_addrs_num, neg_pos_ratio, train_test_ratio
]


data_ph_paras = f"d{dataloader}_c{n_clusters}d3{kmeans_del_class3}a{kmeans_ph_addr_features_concatX}_k{kmeans_ph_max_addrs_num}{kmeans_ph_not_del_class3_min_addrs_num}_N{NMF_embedding_len_all}"


def create_results_ml(model_n):
    import pandas as pd
    results_df_columns = ["Accuracy", "Precision_neg", "Precision_pos", "Recall_neg", "Recall_pos", "F1-score_neg",
                          "F1-score_pos", "AUC"]
    parameter_columns = ["seed", "dataloader", "addrs_of_tx", "ph_lib_np", "select_D_from_maxnum", "maxdim",
                         "tx_addr_max_num", "tx_addr_max_maxnum", "NMF_n_clusters", "n_clusters", "kmeans_del_class3",
                         "attr_features_type", "NMF_embedding_len_all", "ph_embedding_len",
                         "kmeans_ph_addr_features_concatX",
                         "kmeans_ph_addr_features_concatX_reduce_dim",
                         "kmeans_ph_max_addrs_num", "kmeans_ph_not_del_class3_min_addrs_num", "neg_pos_ratio",
                         "train_test_ratio"]
    results_df_columns.extend(parameter_columns)
    results_df_path = f"./results/ml/ph_{model_n}.csv"
    if not os.path.exists(absolute_path(results_df_path)):
        result = pd.DataFrame(columns=results_df_columns)
        result.to_csv(absolute_path(results_df_path), index=False)















