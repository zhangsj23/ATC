# -*- coding: utf-8 -*-

import time
import warnings

import numpy as np
import gudhi as gd
import gudhi.representations
import matplotlib.pyplot as plt
import pandas as pd
from gudhi.representations import PersistenceImage
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from scipy.spatial.distance import pdist, squareform

from models.matrix_decomposition import reset_addr_edges_index, structure_features_sp, NMF_embeddings
from models.reduce_dim import df_reduce_dim_by_pca
from train.ph_config_deploy import *


from tqdm import tqdm

from dataloader.loader import dataloader_addrsOfTx_noUnknownTx, dataloader_addrsOfTx, get_txs_class_time_by_array
from utils.common_utils import scaler_data, sk_max_abs_scaler
from utils.config_utils import get_config, get_config_option
from utils.dataset_utils import read_path_csv, get_addrs_feature_class_concat_tx
from utils.file_utils import absolute_path
from train.ph_config_deploy import *
from utils.plot_utils import plot_points



def compute_persistence_diagrams_gd_rips_complex(X, maxdim):
    """X: 点云"""
    rips_complex = gd.RipsComplex(points=X)
    simplex_tree = rips_complex.create_simplex_tree(max_dimension=maxdim)
    simplex_tree.persistence()
    diag_list = []
    for i in range(maxdim+1):
        d = simplex_tree.persistence_intervals_in_dimension(i)
        print("---------compute_persistence_diagrams_gd_rips_complex----------")
        print(f"i: {i}, d: {d}")
        diag_list.append(d)
    return diag_list



def extract_features_gd_landscape_Dx(diags, D):

    diags_D = []
    i = 0
    max_birth = 0
    max_death = 0
    for diag_array in diags:
        # print(diag_array[1])
        # print("--------------------------")
        # print(diag_array[2])
        if D == -1:
            print(f"len1: {len(diag_array[0])+len(diag_array[1])+len(diag_array[2])}")
            diag_array = np.vstack(diag_array)
            print(f"len2: {len(diag_array)}")
        else:
            diag_array = diag_array[D]
        i += 1
        print(f"i: {i}")
        # print(diag_array)
        # break
        diag_array = diag_array[~np.isinf(diag_array).any(axis=1)]
        # assert len(diag_array) != 0
        diags_D.append(diag_array)
        print(f"max: {np.max(diag_array, axis=0)}")
        max_birth = max(max_birth, np.max(diag_array, axis=0)[0])
        max_death = max(max_death, np.max(diag_array, axis=0)[1])
    print(f"all max: {max_birth} {max_death}")
    # max_birth = 15
    # max_death = 15

    v_list = []
    if "image" in dataloader:

        pixels = [50, 50]
        spread = 1.0
        persistence_image = PersistenceImage(bandwidth=spread, weight=lambda x: x[1] - x[0], im_range=[0, max_birth, 0, max_death],
                                             resolution=pixels)  # , im_range=[0, 1, 0, 1]
        for diag in diags_D:
            # print("==============================")
            # print(diag)
            pers_image = persistence_image.fit_transform([diag])
            # plot_pers_image(pers_image[0], [50, 50])
            v_list.append(list(pers_image[0]))
        print("*************************")
        if "imagePCA" in dataloader:
            # print("PCA start!")
            pca = PCA(n_components=ph_embedding_len, random_state=seed)
            v_list = pca.fit_transform(scaler_data(v_list))
            # print("PCA extracted features:", v_list)
            print("PCA extracted features shape:", v_list.shape)
            # print("Explained variance ratio:", pca.explained_variance_ratio_)
        elif "imageNMF" in dataloader:
            v_list = NMF_embeddings(scaler_data(v_list), ph_embedding_len)
            # print("NMF extracted features:", v_list)
            print("NMF extracted features shape:", v_list.shape)

    else:
        for diag in diags_D:
            SH = gd.representations.Silhouette(resolution=ph_embedding_len, weight=lambda x: np.power(x[1] - x[0], 1))
            v_list.append(SH.fit_transform([diag])[0])
    return np.array(v_list)


def get_ph_features_gudhi(dataset_name):
    data = np.load(kmeans_ph_dgms_class_npz_path if addrs_of_tx.startswith("km") else ph_dgms_class_npz_path, allow_pickle=True)
    dgms_array = data["dgms_array"]
    tx_class_array = data["tx_class_array"]
    time_step_array = data["time_step_array"]
    if addrs_of_tx.startswith("km"):
        txIds_array = data["txIds_array"]
        txId_array = np.array([txId for txIds in txIds_array for txId in txIds])
        repeat_counts = [len(txIds) for txIds in txIds_array]
        ph_features_array = extract_features_gd_landscape_Dx(dgms_array, D=D)
        repeated_ph_features_array = np.vstack([np.repeat(ph_features_array[i:i+1], count, axis=0) for i, count in enumerate(repeat_counts)])
        ph_features_array = repeated_ph_features_array
        print(len(ph_features_array))
    else:
        txId_array = data["txId_array"]
        ph_features_array = extract_features_gd_landscape_Dx(dgms_array, D=D)
    return ph_features_array, txId_array, tx_class_array, time_step_array


def get_ph_dgms_gudhi(dataset_name):
    st = time.time()
    data_dict, _, feature_start, tx_class_list, time_step_list = dataloader_addrsOfTx_noUnknownTx(dataset_name) if addrs_of_tx == "only" else dataloader_addrsOfTx(dataset_name)
    dgms_list = []
    txId_list = list(data_dict.keys())
    # warnings.filterwarnings("ignore", category=UserWarning)
    i = 0
    for addrs in tqdm(data_dict.values(), desc='[ph] dgms_gudhi: '):
        addrs_features = addrs[:, feature_start:]
        print("-------------------------------")
        i += 1
        print(f"start: {i}")
        print(addrs_features.shape)
        print(f"txId: {txId_list[i-1]}, tx class: {tx_class_list[i-1]}")
        diag_list = compute_persistence_diagrams_gd_rips_complex(addrs_features, maxdim)
        dgms_list.append(diag_list)
        # plot_diagrams(dgms, title='test1 Persistence Diagram')
        # if i == 10: break
    et = time.time()
    print(f"run time: {et - st:.6f} s")  # -173.338583 s(maxdim=2，4个)
    np.savez(ph_dgms_class_npz_path, dgms_array=np.array(dgms_list, dtype=object), txId_array=txId_list, tx_class_array=tx_class_list, time_step_array=time_step_list)


###################################

def get_kmeans_txs_addrs_ph_dgms_gudhi():
    after_kmeans_get_txs_addrs_only_npz_path = absolute_path(
        path_config[dataset_name]["after_kmeans_get_txs_addrs_only_npz"].format(
            n_clusters=n_clusters, kmeans_del_class3=kmeans_del_class3))
    print(after_kmeans_get_txs_addrs_only_npz_path)
    data_npz = np.load(after_kmeans_get_txs_addrs_only_npz_path, allow_pickle=True)
    txIds_array = data_npz["txIds_array"]
    addrs_array = data_npz["addrs_array"]
    tx_class_list, time_step_list = get_txs_class_time_by_array(txIds_array)

    if kmeans_ph_addr_features_concatX == "tx":
        # print(f"重新构建address的特征: addr+tx")
        addrs_features_classes, features_start = get_addrs_feature_class_concat_tx()
        addrs_features_classes = df_reduce_dim_by_pca(addrs_features_classes, features_start)
    elif kmeans_ph_addr_features_concatX == "tx-structs":
        # print(f"重新构建address的特征: PCA(addr+tx+structs)")
        addrs_features_classes, features_start = get_addrs_feature_class_concat_tx()
        # Get address_structure_features_NMF50.csv
        # mapped_edges = reset_addr_edges_index(list(addrs_features_classes["address"]))
        # structures = sk_max_abs_scaler(structure_features_sp(mapped_edges, addrs_features_classes.shape[0]))
        # print(2 in structures.data)

        # structures = NMF_embeddings(structures, kmeans_ph_addr_features_concatX_reduce_dim_dim)
        # structures_df = pd.DataFrame(structures, columns=[f"addr_structure_{k}" for k in range(structures.shape[1])])
        # pd.concat([addrs_features_classes[["address"]], structures_df], axis=1).to_csv(address_structure_features_NMF_path, index=False)
        structures_df = pd.read_csv(address_structure_features_NMF_path)
        addrs_features_classes = pd.concat([addrs_features_classes, structures_df.iloc[:, 1:]], axis=1)
        addrs_features_classes.iloc[:, features_start:] = scaler_data(addrs_features_classes.iloc[:, features_start:])
        addrs_features_classes = df_reduce_dim_by_pca(addrs_features_classes, features_start)
    else:
        # print(f"构建address的特征: addr")
        addrs_features_classes = read_path_csv(dataset_name, "tx_with_addrs_features_only")
        features_start = 6
    addrs_features_classes.iloc[:, features_start:] = scaler_data(addrs_features_classes.iloc[:, features_start:])

    dgms_list = []
    i, j, q, p = 0, 0, 0, 0
    np.random.seed(seed)
    for addrs in tqdm(addrs_array, desc="[ph] get_kmeans_txs_addrs_ph_dgms_gudhi: "):
        print("-------------------------------")
        i += 1
        addrs = pd.DataFrame(addrs[:, 0], columns=["address"])
        addrs_features = pd.merge(addrs, addrs_features_classes, how="left", on="address")

        addrs_num_after_del3 = sum(addrs_features["addr_class"] != 3)
        if addrs_num_after_del3 < kmeans_ph_not_del_class3_min_addrs_num:
            addrs_not3_indexs = np.where(addrs_features["addr_class"] != 3)[0]
            addrs_3_indexs = np.where(addrs_features["addr_class"] == 3)[0]
            if len(addrs_3_indexs) > kmeans_ph_max_addrs_num-addrs_num_after_del3:
                addrs_3_select_indexs = np.random.choice(addrs_3_indexs, kmeans_ph_max_addrs_num-addrs_num_after_del3, replace=False)
                p += 1
                print(f"select max addrs success[have class3]! {p}次")
            else:
                addrs_3_select_indexs = addrs_3_indexs
            select_indexs = np.sort(np.concatenate((addrs_not3_indexs, addrs_3_select_indexs)))
        elif addrs_num_after_del3 > kmeans_ph_max_addrs_num:
            addrs_not3_indexs = np.where(addrs_features["addr_class"] != 3)[0]
            select_indexs = np.random.choice(addrs_not3_indexs, kmeans_ph_max_addrs_num, replace=False)
            q += 1
            print(f"select max addrs success[don't have class3]! {q}次")
        else:
            select_indexs = np.where(addrs_features["addr_class"] != 3)[0]
            j += 1
            print(f"del addr_class == 3 success! {j}次")
        # print(f"选择的addrs的数量：{len(select_indexs)}")
        addrs_features = addrs_features.iloc[select_indexs, :].reset_index(drop=True)

        addrs_features = np.array(addrs_features.iloc[:, features_start:])
        # print(addrs_features.info())
        # print(f"start: {i}, txs len: {len(txIds_array[i-1])}")
        print(addrs_features.shape)
        diag_list = compute_persistence_diagrams_gd_rips_complex(addrs_features, maxdim)
        dgms_list.append(diag_list)
    # print(f"j: {j}, q: {q}")
    kmeans_ph_dgms_class_npz_path = absolute_path(
        get_config_option("path", dataset_name, "kmeans_ph_dgms_class_npz").format(maxdim=maxdim, num=tx_addr_max_num,
                                                                                   maxnum=tx_addr_max_maxnum,
                                                                                   ph_lib_np=ph_lib_np,
                                                                                   addrs_of_tx="km-tx"+str(n_clusters),
                                                                                   kmeans_ph_not_del_class3_min_addrs_num=kmeans_ph_not_del_class3_min_addrs_num,
                                                                                   kmeans_ph_max_addrs_num=kmeans_ph_max_addrs_num,
                                                                                   kmeans_ph_addr_features_concatX=kmeans_ph_addr_features_concatX,
                                                                                   kmeans_del_class3=kmeans_del_class3))

    np.savez(kmeans_ph_dgms_class_npz_path, dgms_array=np.array(dgms_list, dtype=object), txIds_array=txIds_array, tx_class_array=tx_class_list,
             time_step_array=time_step_list)


if __name__ == '__main__':
    dataset_name = "elliptic++"
    # get_ph_dgms_gudhi(dataset_name)
    # get_ph_features_gudhi(dataset_name)
    get_kmeans_txs_addrs_ph_dgms_gudhi()



