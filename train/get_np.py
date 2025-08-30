from models.PH.ph_gudhi import get_ph_dgms_gudhi, get_kmeans_txs_addrs_ph_dgms_gudhi
from models.kmeans import evaluate_kmeans
from utils.dataset_utils import get_txs_feature_class, kmeans_tx_labels_npz
from ph_config_deploy import *

print("Getting kmeans_tx_only_npz!")
features_df, txId_df, classes_df = get_txs_feature_class()
evaluate_kmeans(features_df, txId_df, classes_df, n_clusters)

print("Getting after_kmeans_get_txs_addrs_only_npz!")
kmeans_tx_labels_npz()

print("Getting ph_dgms_class_npz!")
dataset_name = "elliptic++"
get_ph_dgms_gudhi(dataset_name)

print("Getting kmeans_ph_dgms_class_npz!")
get_kmeans_txs_addrs_ph_dgms_gudhi()



