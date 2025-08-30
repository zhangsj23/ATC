# -*- coding: utf-8 -*-

import time

import numpy
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from train.ph_config_deploy import *
from utils.common_utils import scaler_data
from utils.config_utils import get_config_option
from utils.dataset_utils import read_path_csv, address_features, df2dict_np, df2dict_np_allin
from utils.file_utils import absolute_path


def tx_with_addrs_only(dataset_name):
    addrTx = read_path_csv(dataset_name, "AddrTxValue_edgelist")[["txId","input_address","input_value"]]
    txAddr = read_path_csv(dataset_name, "TxAddrValue_edgelist")[["txId","output_address","output_value"]]
    addrTx.columns = ["txId", "address", "addr_tx_value"]
    txAddr.columns = ["txId", "address", "addr_tx_value"]
    addrs_features_classes = read_path_csv(
        dataset_name, "wallets_features_classes_combined_notime_norepeat")

    addrTx = pd.merge(addrTx, addrs_features_classes, how="left", on="address")
    addrTx["in_or_out"] = 0
    txAddr = pd.merge(txAddr, addrs_features_classes, how="left", on="address")
    txAddr["in_or_out"] = 1

    features = ["address", "txId", "class", "in_or_out", "addr_tx_value"]
    features.extend(address_features("origin"))
    addrTx = addrTx[features]
    txAddr = txAddr[features]
    addrs_features_classes = pd.concat([addrTx, txAddr], axis=0)
    addrs_features_classes.rename(columns={"class": "addr_class"}, inplace=True)
    txs_time_class = read_path_csv(dataset_name, "txs_time_class")
    txs_time_class.columns = ["txId", "Time step", "tx_class"]

    addrs_features_classes = pd.merge(addrs_features_classes, txs_time_class, on="txId")
    features = ["address", "txId", "Time step", "tx_class", "addr_class", "in_or_out", "addr_tx_value"]
    features.extend(address_features("origin"))
    addrs_features_classes = addrs_features_classes[features]
    # print(f"合并后：{addrs_features_classes.shape}")  # (1314241, 60)
    # print(f"去重后：{addrs_features_classes.drop_duplicates().shape}")  # (1314241, 60)

    addrs_features_classes["tx_class"] = addrs_features_classes["tx_class"].astype(str).replace("2", "0").astype("int64")
    addrs_features_classes["addr_class"] = addrs_features_classes["addr_class"].astype(str).replace("2", "0").astype(
        "int64")

    addrs_features_classes.to_csv(
        absolute_path(get_config_option("path", dataset_name, "tx_with_addrs_features_only")), header=True, index=False)

def dataloader_addrsOfTx_noUnknownTx(dataset_name):
    addrs_features_classes = read_path_csv(dataset_name, "tx_with_addrs_features_only")
    # print(addrs_features_classes.shape)  # (1314241, 61)
    addrs_features_classes = addrs_features_classes[addrs_features_classes["tx_class"] != 3]
    # print(addrs_features_classes.shape)  # (473078, 61)
    # print(addrs_features_classes[addrs_features_classes["tx_class"]==1].shape)  # (18646, 61)

    feature_start = 5
    addrs_features_classes.iloc[:, (feature_start+1):] = scaler_data(addrs_features_classes.iloc[:, (feature_start+1):])

    print("start!")
    start_time = time.time()
    addrs_features_classes_dict, feature_names = df2dict_np(addrs_features_classes, "txId")
    end_time = time.time()
    elapsed_time = end_time - start_time
    # print(f"代码运行时间: {elapsed_time:.6f} 秒")
    print(feature_names)
    tx_class_list, time_step_list = get_tx_class_time_by_dict(addrs_features_classes_dict, addrs_features_classes)
    return addrs_features_classes_dict, feature_names, feature_start, tx_class_list, time_step_list


def dataloader_addrsOfTx(dataset_name):
    addrs_features_classes = read_path_csv(dataset_name, "tx_with_addrs_features_only")
    # print(addrs_features_classes.shape)  # (1314241, 61)
    feature_start = 5
    addrs_features_classes.iloc[:, (feature_start+1):] = scaler_data(addrs_features_classes.iloc[:, (feature_start+1):])

    print("start!")
    start_time = time.time()
    addrTx = read_path_csv(dataset_name, "AddrTx_edgelist")
    addrs_features_classes_dict, feature_names = df2dict_np_allin(addrs_features_classes, "txId", addrTx)
    end_time = time.time()
    elapsed_time = end_time - start_time
    # print(f"代码运行时间: {elapsed_time:.6f} 秒")
    print(feature_names)
    tx_class_list, time_step_list = get_tx_class_time_by_dict(addrs_features_classes_dict, addrs_features_classes)

    if get_config_option("model", "all", "addrs_of_tx") == "user-3":
        mask = [tx_class != 3 for tx_class in tx_class_list]
        txId_sub = [value for value, flag in zip(list(addrs_features_classes_dict.keys()), mask) if flag]
        addrs_features_classes_dict = {key: addrs_features_classes_dict[key] for key in txId_sub}
        # print(len(txId_sub))  #46045
        tx_class_list = [value for value, flag in zip(tx_class_list, mask) if flag]
        time_step_list = [value for value, flag in zip(time_step_list, mask) if flag]
    return addrs_features_classes_dict, feature_names, feature_start, tx_class_list, time_step_list


def get_tx_class_time_by_dict(addrs_features_classes_dict, addrs_features_classes):

    txId = pd.DataFrame(list(addrs_features_classes_dict.keys()), columns=['txId'])
    tx_classes = addrs_features_classes[["txId", "tx_class", "Time step"]].drop_duplicates()
    tx_classes = pd.merge(txId, tx_classes, how="left", on="txId")
    # print(txId.shape)  # (46045, 1)
    # print(txId.head(10))
    # print(tx_classes.shape)
    # print(tx_classes.head(10))
    tx_class_list = list(tx_classes["tx_class"])
    time_step_list = list(tx_classes["Time step"])
    # print(len(time_step_list))  # 46045
    assert time_step_list == sorted(time_step_list)
    return tx_class_list, time_step_list



###################################
def get_txs_class_time_by_array(txIds_array):

    txId_list = [txId for txIds in txIds_array for txId in txIds]
    txId = pd.DataFrame(txId_list, columns=['txId'])
    txs_time_class_df = read_path_csv(dataset_name, "txs_time_class")
    tx_classes = txs_time_class_df[["txId", "class", "Time step"]].drop_duplicates()
    tx_classes = pd.merge(txId, tx_classes, how="left", on="txId")
    class_array = np.array(tx_classes["class"])
    class_array[class_array == 2] = 0
    tx_class_list = list(class_array)
    time_step_list = list(tx_classes["Time step"])
    return tx_class_list, time_step_list



# def test():
#     dataset_name = get_config_option("dataset", "elliptic++", "dataset_name")
#     addrs_features_classes = read_path_csv(dataset_name, "tx_with_addrs_features_only")
#     txs_features = read_path_csv(dataset_name, "txs_features")
#     fs = ["num_input_addresses", "num_output_addresses"]
#     print(txs_features[txs_features["txId"] == 89273][fs])
#     # print(addrs_features_classes[addrs_features_classes["txId"] == 89273])  # 1GX28yLjVWux7ws4UQ9FB4MnLH4UKTPK2z
#     print(addrs_features_classes[addrs_features_classes["txId"] == 89273].shape)  # (13108, 61)


if __name__ == '__main__':
    # tx_with_addrs_only(get_config_option("dataset", "elliptic++", "dataset_name"))
    # dataloader_addrsOfTx_noUnknownTx(get_config_option("dataset", "elliptic++", "dataset_name"))
    # test()
    dataset_name = get_config_option("dataset", "elliptic++", "dataset_name")
    dataloader_addrsOfTx(dataset_name)

    # # test1
    # addrTx = read_path_csv("AddrTx_edgelist")
    # txAddr = read_path_csv("TxAddr_edgelist")
    # print(addrTx.shape)  # (477117, 2)
    # print(addrTx.drop_duplicates().shape)  # (477117, 2)
    # print(txAddr.shape)  # (837124, 2)
    # print(txAddr.drop_duplicates().shape)  # (837124, 2)  1,314,241
