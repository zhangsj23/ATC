import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from utils.file_utils import create_csv, absolute_path


def save_test_y_results(test_txId, test_y, test_y_pred, train_results_path):
    if not os.path.exists(absolute_path(train_results_path)):
        os.makedirs(absolute_path(train_results_path))
    test_txId_and_y_and_y_pred_path = absolute_path(f"{train_results_path}/test_txId_and_y_and_y_pred.csv")
    test_txId_and_y_and_y_pred_columns = ["txId", "class", "class_pred"]
    if not os.path.exists(test_txId_and_y_and_y_pred_path):
        create_csv(test_txId_and_y_and_y_pred_path, test_txId_and_y_and_y_pred_columns)
    test_txId_and_y_and_y_pred_df = pd.DataFrame(columns=test_txId_and_y_and_y_pred_columns)
    test_txId_and_y_and_y_pred_df["txId"] = pd.Series(test_txId).astype(int)
    test_txId_and_y_and_y_pred_df["class"] = pd.Series(test_y).astype(int)
    test_txId_and_y_and_y_pred_df["class_pred"] = pd.Series(test_y_pred).astype(int)
    test_txId_and_y_and_y_pred_df.to_csv(test_txId_and_y_and_y_pred_path, index=False)
