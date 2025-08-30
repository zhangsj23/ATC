# -*- coding: utf-8 -*-

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score, accuracy_score, f1_score, precision_score, recall_score

from train.train_common import save_test_y_results
from train.ph_config_deploy import *
from dataloader.ph_loader import ph_loader

from utils.config_utils import get_config_option
from utils.file_utils import writerow_csv

"""
Random Forest
"""


def RF(train_x, train_y, train_txId, test_x, test_y, test_txId):
    # Parameter setting
    random_state = int(get_config_option("model", "all", "seed"))
    n_estimators = 200
    max_features = "sqrt"
    max_depth = None
    min_samples_split = 2

    # Model
    rfc = RandomForestClassifier(n_estimators=n_estimators, max_features=max_features, max_depth=max_depth,
                                 min_samples_split=min_samples_split, random_state=random_state)

    rfc = rfc.fit(train_x, train_y)  # Train

    test_y_pred = rfc.predict(test_x)  # Test
    acc = accuracy_score(test_y, test_y_pred)
    precision = precision_score(test_y, test_y_pred, average=None)
    F1 = f1_score(test_y, test_y_pred, average=None)
    recall = recall_score(test_y, test_y_pred, average=None)
    auc = roc_auc_score(test_y, test_y_pred)

    # txId_and_y_and_y_pred
    model_paras = (f"{data_ph_paras}/"
                   f"n{n_estimators}_af{max_features}_ad{max_depth}_iss{min_samples_split}")
    path_config = get_config("path")
    train_results_path = path_config["elliptic++"]["train_results_path"].format(
        model_type="ml", model_name="RF", model_paras=model_paras
    )
    save_test_y_results(test_txId, test_y, test_y_pred, train_results_path)

    create_results_ml("RF")
    print(f"Random Forest Accuracy: {acc}, Precision: {precision}, F1-score: {F1}, Recall: {recall}, AUC: {auc}")
    result = [acc, precision[0], precision[1], recall[0], recall[1], F1[0], F1[1], auc]
    results_df_path = "./results/ml/ph_RF.csv"
    result.extend(current_results_list)
    result.extend([n_estimators])
    writerow_csv(absolute_path(results_df_path), result)

    return "RF", acc, precision[0], precision[1], recall[0], recall[1], F1[0], F1[1], auc

if __name__ == '__main__':
    # Get train data and test data
    train_x, train_y, train_txId, test_x, test_y, test_txId = ph_loader(dataset_name="elliptic++")
    RF(train_x, train_y, train_txId, test_x, test_y, test_txId)

    