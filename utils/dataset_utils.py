# -*- coding: utf-8 -*-

from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm

from train.ph_config_deploy import *
from utils.common_utils import scaler_data
from utils.config_utils import get_config, get_config_option
from utils.file_utils import absolute_path


def df2dict_np(df, key_name):
    result_dict = {}
    value_names = df.columns.tolist()
    value_names.remove(key_name)
    for _, row in df.iterrows():
        key = row[key_name]
        value = row.drop(key_name).to_numpy()
        if key in result_dict:
            result_dict[key].append(value)
        else:
            result_dict[key] = [value]

    for key in result_dict:
        value_array = np.array(result_dict[key])
        result_dict[key] = select_value(value_array, 0, tx_addr_max_num, tx_addr_max_maxnum) if value_array.shape[0] > tx_addr_max_num and tx_addr_max_num > 0 else value_array
    # np_path = absolute_path(get_config_option("path", "elliptic++", "tx_addrs_dict_npz").format(
    #     num=tx_addr_max_num, maxnum=tx_addr_max_maxnum))
    # np.savez(np_path, **{str(key): value for key, value in result_dict.items()})
    return result_dict, value_names


def df2dict_np_all_addrs(df, key_name):

    result_dict = {}
    value_names = df.columns.tolist()
    value_names.remove(key_name)
    for _, row in df.iterrows():
        key = row[key_name]
        value = row.drop(key_name).to_numpy()
        if key in result_dict:
            result_dict[key].append(value)
        else:
            result_dict[key] = [value]

    for key in result_dict:
        result_dict[key] = np.array(result_dict[key])
    return result_dict, value_names


def df2dict_np_allin(df, key_name, addrTx):

    addrTx_dict = addrTx.groupby('input_address')['txId'].apply(list).to_dict()
    # print(addrTx_dict["1GX28yLjVWux7ws4UQ9FB4MnLH4UKTPK2z"])
    # np_path = absolute_path(get_config_option("path", "elliptic++", "tx_addrs_dict_npz").format(
    #     num=tx_addr_max_num, maxnum=tx_addr_max_maxnum))
    # loaded_data = np.load(np_path, allow_pickle=True)

    # result_dict = {int(key): loaded_data[key] for key in loaded_data}

    result_dict, value_names = df2dict_np(df, key_name)

    results_info = []
    new_result_dict = {}
    for key in tqdm(result_dict, desc="input addresses added: "):
        # txId: 272282344, tx_class: 0, tx_set len: 67, addr_set len: 3, value len: 4, value de len: 4
        # txId: 3326534, tx_class: 0, tx_set len: 93, addr_set len: 78, value len: 11010051, value de len: 78
        value_array = np.array(result_dict[key])
        key_tx_time = value_array[0, 1]
        key_tx_class = value_array[0, 2]
        in_addr_list = value_array[value_array[:, 4] == 0, 0].tolist()
        in_addr_tx_list = []
        [in_addr_tx_list.extend(addrTx_dict[key]) for key in in_addr_list]
        in_addr_tx_set = set(in_addr_tx_list)
        in_addr_tx_set.remove(key)
        user_addrs_list = [result_dict[key]]
        for tx in in_addr_tx_set:
            addrs = result_dict[tx]
            user_addrs_list.append(addrs[addrs[:, 4] == 0, :])
        new_result_dict[key] = np.vstack(user_addrs_list)
        unique_value = np.array(list(set(tuple(x) for x in result_dict[key])))
        print(f"txId: {key}, Time: {key_tx_time}, tx_class: {key_tx_class}, tx_set len: {len(in_addr_tx_set)+1}, addr_set len: {len(set(result_dict[key][:, 0]))}, value len: {len(result_dict[key])}, value de len: {len(unique_value)}")
        # results_info.append([key, key_tx_time, key_tx_class, len(in_addr_tx_set)+1, len(set(result_dict[key][:, 0])), len(result_dict[key]), len(unique_value)])
    # results_info_df = pd.DataFrame(results_info, columns=["txId", "Time step", "tx_class", "tx_set_len", "addr_set_len", "value_addr_len", "value_addr_de_len"])
    # results_info_df.to_csv("df2dict_np_allin_results_info_df.csv", index=False, header=True)
    # np_path = absolute_path(
    #     get_config_option("path", "elliptic++", "tx_user_addrs_dict_npz").format(num=tx_addr_max_num, maxnum=tx_addr_max_maxnum))
    # np.savez(np_path, **{str(key): value for key, value in new_result_dict.items()})
    return result_dict, value_names


def get_txs():
    txs_features = read_path_csv("elliptic++", "txs_features_classes_combined")  # txId,Time step,class
    txs_features = del_no_addrs_of_tx(txs_features)
    txs_features = txs_features.sort_values(by="Time step")  # 从小到大排序
    txs_features.loc[txs_features["class"] == 2, ['class']] = 0
    # print(txs_features.shape)
    # print(list(txs_features.iloc[:, :168].columns))
    # print(txs_features.iloc[:, :168].shape)
    return txs_features.iloc[:, :168]   # (203769, 186)
    # return txs_features  # (203769, 186)

def del_no_addrs_of_tx(txs_features):
    txs = read_path_csv(dataset_name, "tx_with_addrs_features_only")[["txId"]].drop_duplicates()
    # print(txs_features.shape)
    # print(txs.shape)
    txs_features = pd.merge(txs_features, txs, on="txId")
    # print(txs_features.shape)
    return txs_features

def get_txs_feature_class():
    txs_features = get_txs()  # txId,Time step,class
    # print(txs_features.shape)
    # print(txs_features.columns[:168])
    features_df = txs_features.iloc[:, 3:]
    txId_df = txs_features[["txId"]]
    classes_df = txs_features[["class"]]
    return features_df, txId_df, classes_df


def get_addrs_feature_class():

    tx_with_addrs_features_only = read_path_csv(dataset_name, "tx_with_addrs_features_only")
    # addrs_features = addrs_features.sort_values(by="Time step")
    # features_df = addrs_features.iloc[:, 2:]
    # classes_df = addrs_features[["class"]]
    features_start = 6
    tx_with_addrs_features_only.iloc[:, features_start:] = scaler_data(
        tx_with_addrs_features_only.iloc[:, features_start:])
    return tx_with_addrs_features_only, features_start


def get_addrs_feature_class_concat_tx():

    tx_with_addrs_features_only = read_path_csv(dataset_name, "tx_with_addrs_features_only")
    txs_features = get_txs()
    txs_features = txs_features.drop(columns=["Time step", "class"])
    addr_features_concat_tx_features = pd.merge(tx_with_addrs_features_only, txs_features, how="left", on="txId")
    features_start = 6
    # print(f"DataFrame 中是否有 NaN 值: {addr_features_concat_tx_features.isna().values.any()}")
    # nan_rows = addr_features_concat_tx_features[addr_features_concat_tx_features.isna().any(axis=1)]
    # nan_row_indices = nan_rows.index.tolist()
    # nan_rows.to_csv("NaN.csv")
    addr_features_concat_tx_features.iloc[:, features_start:] = scaler_data(addr_features_concat_tx_features.iloc[:, features_start:])
    return addr_features_concat_tx_features, features_start


def select_value(value, col, select_num, max_num):
    all_out_value = value[value[:, 4] != 0, :]
    if len(all_out_value) > 100:
        all_in_value = value[value[:, 4] == 0, :]
        sorted_value = all_out_value[all_out_value[:, col].argsort()[::-1]]
        first_part = sorted_value[:max_num]
        second_part = sorted_value[max_num:]
        np.random.seed(int(get_config_option("model", "all", "seed")))
        third_part = second_part[np.random.choice(second_part.shape[0], select_num-max_num, replace=False)]
        results = np.vstack((all_in_value, first_part, third_part))
    else:
        results = value
    return results


def kmeans_tx_labels_npz():
    print(f"loading kmeans_tx_only_npz_path: {kmeans_tx_only_npz_path}")
    data = np.load(kmeans_tx_only_npz_path, allow_pickle=True)
    txId_array = data["txId_array"]
    pred_labels_array = data["pred_classes_array"]  # labels

    if kmeans_del_class3.endswith("aT"):
        classes_array = data["classes_array"]
        del_class3_indexs = np.where(classes_array != 3)[0]
        txId_array = txId_array[del_class3_indexs]
        pred_labels_array = pred_labels_array[del_class3_indexs]

    txIds_list = []
    addrs_tx = read_path_csv(dataset_name, "tx_with_addrs_features_only").iloc[:, :7]
    tx_addrs_dict, _ = df2dict_np(addrs_tx, "txId")
    for label in tqdm(range(n_clusters), desc="[n_clusters] get txIds: "):
        label_indexs = np.where(pred_labels_array == label)[0]
        txIds = list(txId_array[label_indexs])
        filtered_txIds = list(filter(lambda x: x in tx_addrs_dict, txIds))
        txIds_list.append(filtered_txIds) if len(filtered_txIds) > 0 else []

    addrs_list = []
    for txIds in tqdm(txIds_list, desc="[n_clusters] get addrs by txIds: "):
        addrs = []
        [addrs.extend(tx_addrs_dict[tx]) for tx in txIds]
        addrs_list.append(np.vstack(addrs))
    np.savez(after_kmeans_get_txs_addrs_only_npz_path, txIds_array=np.array(txIds_list, dtype=object),
             addrs_array=np.array(addrs_list, dtype=object))


def read_path_csv(dataset_name, path_name):
    path_config = get_config('path')
    return pd.read_csv(absolute_path(path_config[dataset_name][path_name]))


def read_np(dataset_name):
    np_path = absolute_path(
        get_config_option("path", dataset_name, "ph_dgms_class_npz").format(
            maxdim=maxdim, num=tx_addr_max_num, maxnum=tx_addr_max_maxnum, ph_lib_np=ph_lib_np, addrs_of_tx=addrs_of_tx))
    data = np.load(np_path, allow_pickle=True)
    dgms_array = data["dgms_list"]
    txId_array = data["txId_list"]
    tx_class_array = data["tx_class_list"]
    time_step_array = data["time_step_list"]
    # print(type(time_step_array))  # <class 'numpy.ndarray'>
    # print(type(dgms_array))  # <class 'numpy.ndarray'>
    # print(type(txId_array))  # <class 'numpy.ndarray'>
    # print(type(dgms_array[0]))  # <class 'numpy.ndarray'>
    return dgms_array, txId_array, tx_class_array, time_step_array


def address_features(type):
    features = None
    if type == "origin":
        features = ["num_txs_as_sender", "num_txs_as receiver","first_block_appeared_in","last_block_appeared_in",
            "lifetime_in_blocks","total_txs","first_sent_block","first_received_block","num_timesteps_appeared_in",
            "btc_transacted_total","btc_transacted_min","btc_transacted_max","btc_transacted_mean","btc_transacted_median",
            "btc_sent_total","btc_sent_min","btc_sent_max","btc_sent_mean","btc_sent_median","btc_received_total",
            "btc_received_min","btc_received_max","btc_received_mean","btc_received_median","fees_total","fees_min",
            "fees_max","fees_mean","fees_median","fees_as_share_total","fees_as_share_min","fees_as_share_max",
            "fees_as_share_mean","fees_as_share_median","blocks_btwn_txs_total","blocks_btwn_txs_min","blocks_btwn_txs_max",
            "blocks_btwn_txs_mean","blocks_btwn_txs_median","blocks_btwn_input_txs_total","blocks_btwn_input_txs_min",
            "blocks_btwn_input_txs_max","blocks_btwn_input_txs_mean","blocks_btwn_input_txs_median",
            "blocks_btwn_output_txs_total","blocks_btwn_output_txs_min","blocks_btwn_output_txs_max",
            "blocks_btwn_output_txs_mean","blocks_btwn_output_txs_median","num_addr_transacted_multiple",
            "transacted_w_address_total","transacted_w_address_min","transacted_w_address_max","transacted_w_address_mean",
            "transacted_w_address_median"]
    return features


if __name__ == '__main__':
    # get_txs()
    # txs_features = read_path_csv("elliptic++", "txs_features")
    # print(list(txs_features.columns))

    kmeans_tx_labels_npz()
    # get_addrs_feature_class_concat_tx()



