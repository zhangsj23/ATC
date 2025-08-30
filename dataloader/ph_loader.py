# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd
from collections import defaultdict
from error.NoDataLoaderError import NoDataLoaderError
from models.PH.ph import get_ph_features
from models.matrix_decomposition import NMF_embeddings
from train.all_config_deploy import n_features_contain_time_step
from train.ph_config_deploy import *
from utils.common_utils import scaler_data
from utils.config_utils import get_config_option
from utils.dataset_utils import df2dict_np, get_addrs_feature_class, get_txs


def sort_by_time_and_txId(features_array, txId_array, class_array, time_step_array):
    if not isinstance(features_array, np.ndarray):
        features_array = np.array(features_array)
    concated_array = np.hstack([features_array, txId_array.reshape(-1, 1), class_array.reshape(-1, 1), time_step_array.reshape(-1, 1)])

    sorted_indices = np.lexsort((concated_array[:, -3], concated_array[:, -1]))
    concated_array = concated_array[sorted_indices]
    features_array = concated_array[:, :-3]
    txId_array = concated_array[:, -3]
    class_array = concated_array[:, -2]
    time_step_array = concated_array[:, -1]
    return features_array, txId_array, class_array, time_step_array


def select_samples_by_neg_pos_ratio(features_array, txId_array, tx_class_array, time_step_array):
    tx_class_array[tx_class_array == 2] = 0
    features_list = []
    txId_list = []
    time_step_list = []
    tx_class_list = []
    np.random.seed(seed)
    print("-----------select_samples_by_neg_pos_ratio--------------")
    for i in range(time_steps):
        print(f"===================================")
        time_indexs = time_step_array == (i+1)
        features_array_i = features_array[time_indexs]
        txId_array_i = txId_array[time_indexs]
        tx_class_array_i = tx_class_array[time_indexs]
        time_step_array_i = time_step_array[time_indexs]
        pos_indexs = np.where(tx_class_array_i == 1)[0]
        neg_indexs = np.where(tx_class_array_i == 0)[0]

        neg_num = neg_pos_ratio * (sum(tx_class_array_i == 1))

        if neg_num < len(neg_indexs):
            neg_indexs = np.random.choice(neg_indexs, size=neg_num, replace=False)
        indexs = np.sort(np.concatenate((neg_indexs, pos_indexs)))
        print(f"time step: {i+1}, select_samples_by_neg_pos_ratio：{neg_pos_ratio}, pos num: {len(pos_indexs)}, total: {len(indexs)}")

        assert len(pos_indexs) * 6 >= len(indexs)
        features_list.append(features_array_i[indexs])
        txId_list.append(txId_array_i[indexs])
        tx_class_list.append(tx_class_array_i[indexs])
        time_step_list.append(time_step_array_i[indexs])
    return np.vstack(features_list), np.hstack(txId_list), np.hstack(tx_class_list), np.hstack(time_step_list)


def train_test_split(features_array, txId_array, tx_class_array, time_step_array):
    return train_test_split_by_train_test_ratio(features_array, txId_array, tx_class_array, time_step_array)


def train_test_split_by_train_test_ratio(features_array, txId_array, tx_class_array, time_step_array):
    tx_class_array[tx_class_array == 2 ] = 0
    train_x_list = []
    train_y_list = []
    train_txId_list = []
    test_x_list = []
    test_y_list = []
    test_txId_list = []
    np.random.seed(seed)
    print("-----------train_test_split_by_train_test_ratio--------------")
    for i in range(time_steps):
        print(f"===================================")
        time_indexs = time_step_array == (i + 1)
        features_array_i = features_array[time_indexs]
        txId_array_i = txId_array[time_indexs]
        tx_class_array_i = tx_class_array[time_indexs]
        pos_indexs = np.where(tx_class_array_i == 1)[0]
        if i == 0: print(f"time step: {i + 1}; pos: {pos_indexs}")
        neg_indexs = np.where(tx_class_array_i == 0)[0]

        train_pos_indexs, test_pos_indexs = train_test_indexs(len(pos_indexs), pos_indexs)
        train_neg_indexs, test_neg_indexs = train_test_indexs(len(neg_indexs), neg_indexs)
        train_indexs = np.sort(np.concatenate((train_pos_indexs, train_neg_indexs)))
        test_indexs = np.sort(np.concatenate((test_pos_indexs, test_neg_indexs)))
        assert np.intersect1d(train_indexs, test_indexs).size == 0
        # assert len(train_indexs) / (len(train_indexs)+len(test_indexs)) <= train_test_ratio/(train_test_ratio+1), \
        #     f"train_indexs: {len(train_indexs)}, test_indexs: {len(test_indexs)}"
        print(
            f"time step: {i + 1}, "
            f"train_y neg：{sum(tx_class_array_i[train_indexs] == 0)}, "
            f"test_y neg：{sum(tx_class_array_i[test_indexs] == 0)}, "
            f"train_y pos：{sum(tx_class_array_i[train_indexs] == 1)}, "
            f"test_y pos：{sum(tx_class_array_i[test_indexs] == 1)}, "
            f"train/all neg：{sum(tx_class_array_i[train_indexs] == 0) / (sum(tx_class_array_i[train_indexs] == 0) + sum(tx_class_array_i[test_indexs] == 0))}, "
            f"train/all pos：{sum(tx_class_array_i[train_indexs] == 1) / (sum(tx_class_array_i[train_indexs] == 1) + sum(tx_class_array_i[test_indexs] == 1))}, "
        )
        train_x_list.append(features_array_i[train_indexs])
        train_y_list.append(tx_class_array_i[train_indexs])
        train_txId_list.append(txId_array_i[train_indexs])
        test_x_list.append(features_array_i[test_indexs])
        test_y_list.append(tx_class_array_i[test_indexs])
        test_txId_list.append(txId_array_i[test_indexs])
    train_x = np.vstack(train_x_list)
    train_y = np.hstack(train_y_list)
    train_txId = np.hstack(train_txId_list)
    test_x = np.vstack(test_x_list)
    test_y = np.hstack(test_y_list)
    test_txId = np.hstack(test_txId_list)
    return train_x, train_y, train_txId, test_x, test_y, test_txId


def train_test_indexs(num, indexs):
    np.random.seed(seed)
    train_num = np.round((num / (train_test_ratio + 1)) * train_test_ratio).astype(int)
    # print("=================================")
    # print(f"samples num: {sum}")
    # print(f"samples index: {indexs}")
    # print(f"samples train_num: {train_num}")
    train_indexs = np.random.choice(indexs, size=train_num, replace=False)
    test_indexs = np.setdiff1d(indexs, train_indexs)
    return train_indexs, test_indexs


def no_ph_ml_dataloader():
    txs_features, txId_array, tx_class_array, time_step_array = no_ph_ml_dataloader_pre()
    txs_features, txId_array, tx_class_array, time_step_array = (
        sort_by_time_and_txId(txs_features, txId_array, tx_class_array, time_step_array))
    if neg_pos_ratio != 0: txs_features, txId_array, tx_class_array, time_step_array = select_samples_by_neg_pos_ratio(
        txs_features, txId_array, tx_class_array, time_step_array)
    train_x, train_y, train_txId, test_x, test_y, test_txId = train_test_split(txs_features, txId_array, tx_class_array, time_step_array)
    # print_illicit_licit_num(train_y, test_y)
    return train_x, train_y, train_txId, test_x, test_y, test_txId


def ph_concat_ml_dataloader():
    ph_features_array, txId_array, tx_class_array, time_step_array = get_ph_features()

    ph_features_array, txId_array, tx_class_array, time_step_array = del_class3(ph_features_array, txId_array, tx_class_array, time_step_array)
    txs_features = get_tx_features_data(txId_array)
    features_array = np.hstack((txs_features, np.array(ph_features_array)))
    features_array, txId_array, tx_class_array, time_step_array = (
        sort_by_time_and_txId(features_array, txId_array, tx_class_array, time_step_array))
    if neg_pos_ratio != 0: features_array, txId_array, tx_class_array, time_step_array = select_samples_by_neg_pos_ratio(
        features_array, txId_array, tx_class_array, time_step_array)
    train_x, train_y, train_txId, test_x, test_y, test_txId = train_test_split(features_array, txId_array, tx_class_array, time_step_array)
    return train_x, train_y, train_txId, test_x, test_y, test_txId


def no_ph_concat_tx_ins_outs_ml_dataloader():
    txId_array, tx_class_array, time_step_array = get_txId_class_time_only()
    txId_array, tx_class_array, time_step_array = (
        del_class3_no_features(txId_array, tx_class_array, time_step_array))
    txs_features = get_tx_features_data(txId_array)
    print(txs_features.shape)  # (46045, 166)
    addrs_mean_array = get_ins_outs_features_data(txId_array)
    print(addrs_mean_array.shape)  # (46045, 112)
    features_array = np.hstack((txs_features, addrs_mean_array))
    print(features_array.shape)  # (46045, 328)

    features_array, txId_array, tx_class_array, time_step_array = (
        sort_by_time_and_txId(features_array, txId_array, tx_class_array, time_step_array))
    if neg_pos_ratio != 0: features_array, txId_array, tx_class_array, time_step_array = select_samples_by_neg_pos_ratio(
        features_array, txId_array, tx_class_array, time_step_array)
    train_x, train_y, train_txId, test_x, test_y, test_txId = train_test_split(features_array, txId_array, tx_class_array, time_step_array)
    print(type(tx_class_array))
    return train_x, train_y.astype("int"), train_txId, test_x, test_y.astype("int"), test_txId


def ph_concat_tx_ins_outs_ml_dataloader():
    features_array, txId_array, tx_class_array, time_step_array = ph_concat_tx_ins_outs_dataloader_pre()
    features_array, txId_array, tx_class_array, time_step_array = (
        sort_by_time_and_txId(features_array, txId_array, tx_class_array, time_step_array))
    if neg_pos_ratio != 0: features_array, txId_array, tx_class_array, time_step_array = select_samples_by_neg_pos_ratio(
        features_array, txId_array, tx_class_array, time_step_array)
    train_x, train_y, train_txId, test_x, test_y, test_txId = train_test_split(features_array, txId_array, tx_class_array, time_step_array)
    return train_x, train_y.astype("int"), train_txId, test_x, test_y.astype("int"), test_txId


def ph_concat_tx_addrs_ml_dataloader():
    features_array, txId_array, tx_class_array, time_step_array = ph_concat_tx_addrs_dataloader_pre()
    features_array, txId_array, tx_class_array, time_step_array = (
        sort_by_time_and_txId(features_array, txId_array, tx_class_array, time_step_array))
    if neg_pos_ratio != 0: features_array, txId_array, tx_class_array, time_step_array = select_samples_by_neg_pos_ratio(
        features_array, txId_array, tx_class_array, time_step_array)
    train_x, train_y, train_txId, test_x, test_y, test_txId = train_test_split(features_array, txId_array, tx_class_array, time_step_array)
    # print_illicit_licit_num(train_y, test_y)
    # print(train_x.shape)
    return train_x, train_y.astype("int"), train_txId, test_x, test_y.astype("int"), test_txId


def ph_concat_tx_ins_outs_dataloader_pre():
    ph_features_array, txId_array, tx_class_array, time_step_array = get_ph_features()
    ph_features_array, txId_array, tx_class_array, time_step_array = (
        del_class3(ph_features_array, txId_array, tx_class_array, time_step_array))

    txs_features = get_tx_features_data(txId_array)

    addrs_mean_array = get_ins_outs_features_data(txId_array)
    print(addrs_mean_array.shape)  # (46045, 112)
    if dataloader == "tx_plus_NMF(ins_outs_ph)_ml" or dataloader.startswith("tx_plus_NMF(ins_outs_ph("):
        NMF_embedding = NMF_embeddings(np.hstack((addrs_mean_array, np.array(scaler_data(ph_features_array)))),
                                       NMF_embedding_len_all)

        features_array = np.hstack((txs_features, NMF_embedding))
    else:
        features_array = np.hstack((txs_features, addrs_mean_array, np.array(ph_features_array)))
    # print(features_array.shape)  # (46045, 328)
    return features_array, txId_array, tx_class_array, time_step_array


def ph_concat_tx_addrs_dataloader_pre():
    ph_features_array, txId_array, tx_class_array, time_step_array = get_ph_features()
    # del class3
    ph_features_array, txId_array, tx_class_array, time_step_array = (
        del_class3(ph_features_array, txId_array, tx_class_array, time_step_array))
    txs_features = get_tx_features_data(txId_array)
    # print(txs_features.shape)  # (46045, 166)

    addrs_mean_array = get_addrs_features_data(txId_array)
    print(addrs_mean_array.shape)  # (46045, 112)
    if dataloader == "tx_plus_NMF(addrs_ph)_ml" or dataloader.startswith("tx_plus_NMF(addrs_ph("):
        NMF_embedding = NMF_embeddings(np.hstack((addrs_mean_array, np.array(scaler_data(ph_features_array)))),
                                       NMF_embedding_len_all)

        features_array = np.hstack((txs_features, NMF_embedding))
    else:
        features_array = np.hstack((txs_features, addrs_mean_array, np.array(ph_features_array)))
    # print(features_array.shape)  # (46045, 328)
    return features_array, txId_array, tx_class_array, time_step_array

def get_addrs_features_data(txId_array):

    tx_with_addrs_features_only, features_start = get_addrs_feature_class()
    result_dict, _ = df2dict_np(tx_with_addrs_features_only, "txId")

    addrs_mean_array = []
    if dataloader == "tx_plus_ins_ph(imagePCA)_ml":
        for txId in txId_array:
            addrs = result_dict[txId]
            in_or_outs = addrs[:, 4]
            addrs_mean = np.mean(addrs[in_or_outs == 0, (features_start - 1):], axis=0).reshape(1, -1)
            addrs_mean_array.append(addrs_mean)
    elif dataloader == "tx_plus_outs_ph(imagePCA)_ml":
        for txId in txId_array:
            addrs = result_dict[txId]
            in_or_outs = addrs[:, 4]
            addrs_mean = np.mean(addrs[in_or_outs == 1, (features_start - 1):], axis=0).reshape(1, -1)
            addrs_mean_array.append(addrs_mean)
    else:
        for txId in txId_array:
            addrs = result_dict[txId]
            addrs_mean = np.mean(addrs[:, (features_start - 1):], axis=0).reshape(1, -1)
            addrs_mean_array.append(addrs_mean)
    addrs_mean_array = np.vstack(addrs_mean_array)
    assert len(addrs_mean_array) == len(txId_array)
    return addrs_mean_array

def get_ins_outs_features_data(txId_array):

    tx_with_addrs_features_only, features_start = get_addrs_feature_class()  # features_start=6
    result_dict, _ = df2dict_np(tx_with_addrs_features_only, "txId")

    addrs_mean_array = []
    for txId in txId_array:
        addrs = result_dict[txId]
        in_or_outs = addrs[:, 4]
        ins_mean = np.mean(addrs[in_or_outs == 0, (features_start - 1):], axis=0)
        outs_mean = np.mean(addrs[in_or_outs == 1, (features_start - 1):], axis=0)
        addrs_mean = np.hstack((ins_mean, outs_mean)).reshape(1, -1)
        addrs_mean_array.append(addrs_mean)
    addrs_mean_array = np.vstack(addrs_mean_array)
    assert len(addrs_mean_array) == len(txId_array)
    return addrs_mean_array


def del_class3(ph_features_array, txId_array, tx_class_array, time_step_array):
    if dataloader_del_class3:
        mask = tx_class_array != 3
        ph_features_array = ph_features_array[mask]
        txId_array = txId_array[mask]
        tx_class_array = tx_class_array[mask]
        time_step_array = time_step_array[mask]
    return ph_features_array, txId_array, tx_class_array, time_step_array


def del_class3_no_features(txId_array, tx_class_array, time_step_array):
    if dataloader_del_class3:
        mask = tx_class_array != 3
        txId_array = txId_array[mask]
        tx_class_array = tx_class_array[mask]
        time_step_array = time_step_array[mask]
    return txId_array, tx_class_array, time_step_array


def get_tx_features_data(txId_array):

    txId = pd.DataFrame(txId_array, columns=['txId'])

    txs_features = get_txs()
    if n_features_contain_time_step:
        txs_features_name = ["Time step"]
        txs_features_name.extend(list(txs_features.columns[3:]))
    else:
        txs_features_name = txs_features.columns[3:]
    txs_features = pd.merge(txId, txs_features, how="left", on="txId")
    assert list(txId_array) == list(txs_features["txId"])
    txs_features = txs_features[txs_features_name].to_numpy()
    return txs_features


def no_ph_ml_dataloader_pre():
    txId_array, tx_class_array, time_step_array = get_txId_class_time_only()
    txId_array, tx_class_array, time_step_array = del_class3_no_features(txId_array, tx_class_array, time_step_array)
    txs_features = get_tx_features_data(txId_array)  # 46045
    return txs_features, txId_array, tx_class_array, time_step_array


def get_txId_class_time_only():
    txs_features = get_txs()[["txId", "class", "Time step"]]
    txId_array = np.array(txs_features["txId"])
    print(f"len tx: {len(txId_array)}")
    tx_class_array = np.array(txs_features["class"])
    time_step_array = np.array(txs_features["Time step"])
    return txId_array, tx_class_array, time_step_array


def ph_loader(dataset_name):
    dataloader = get_config_option("model", "all", "dataloader")
    if dataloader in ["tx_plus_ph(imagePCA)_ml"]:
        return ph_concat_ml_dataloader()
    elif dataloader in ["tx_no_ph_ml"]:
        return no_ph_ml_dataloader()
    elif dataloader in ["tx_plus_ins_outs_ph(imagePCA)_ml"]:
        return ph_concat_tx_ins_outs_ml_dataloader()
    elif dataloader in ["tx_plus_addrs_ph(imagePCA)_ml"]:
        return ph_concat_tx_addrs_ml_dataloader()
    elif dataloader in ["tx_plus_ins_outs_no_ph_ml"]:
        return no_ph_concat_tx_ins_outs_ml_dataloader()
    else:
        raise NoDataLoaderError("No DataLoader.")





