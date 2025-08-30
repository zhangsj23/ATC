# -*- coding: utf-8 -*-

import pandas as pd

from utils.config_utils import get_config
from utils.dataset_utils import read_path_csv
from utils.file_utils import absolute_path


def get_tx_time_class():
    txs_features = read_path_csv("elliptic++", "txs_features_classes_combined")
    path_config = get_config('path')
    txs_features[["txId", "Time step", "class"]].to_csv(absolute_path(path_config['elliptic++']['txs_time_class']), header=True, index=False)


def get_tx_features_class():
    txs_features = read_path_csv("elliptic++", "txs_features")
    features_name = txs_features.columns.tolist()[2:]
    txs_classes = read_path_csv("elliptic++", "txs_classes")
    txs_features = pd.merge(txs_features, txs_classes, on="txId")
    features = ["txId", "Time step", "class"]
    features.extend(features_name)
    txs_features = txs_features[features]
    path_config = get_config('path')
    txs_features.to_csv(absolute_path(path_config['elliptic++']['txs_features_classes_combined']), header=True, index=False)


if __name__ == '__main__':
    get_tx_features_class()
    # get_tx_time_class()

