# How to get data
The paths to all data in the code are documented in [path.conf](..%2Fconfig%2Fpath.conf).
We only uploaded some of the data because the files were too large to upload to github.
The .7z files need to be unzipped. 


## raw data
Download the Elliptic++ dataset on [Github](https://github.com/git-disl/EllipticPlusPlus) to the data folder (check [path.conf](..%2Fconfig%2Fpath.conf) for the exact path) 


## Files in ./data/elliptic_plus_plus/process/
### AddrTxValue_edgelist.csv and TxAddrValue_edgelist.csv
Available from [BigQuery](https://cloud.google.com/bigquery/public-data) based on [txId2hash.csv](https://habr.com/ru/articles/479178/).

### Other files
If you need other files, you can get the desired data by running the functions in some files, such as the files in [process/](..%2Fdataloader%2Fprocess) folder, [loader.py](..%2Fdataloader%2Floader.py) and [dataset_utils.py](..%2Futils%2Fdataset_utils.py).


## Files in ./data/elliptic_plus_plus/np/
Running [train_RF.py](..%2Ftrain%2Ftrain_RF.py) requires the four .npz files recorded in [path.conf](..%2Fconfig%2Fpath.conf).
The .npz files are available by running get_all_np_list() in [dataset_utils.py](..%2Futils%2Fdataset_utils.py).
- kmeans_tx_only_npz: ./models/kmeans.py/evaluate_kmeans()
- after_kmeans_get_txs_addrs_only_npz: .utils/dataset_utils.py/kmeans_tx_labels_npz()
- ph_dgms_class_npz: .models/PH/ph_gudhi.py/get_ph_dgms_gudhi()
- kmeans_ph_dgms_class_npz: .models/PH/ph_gudhi.py/get_kmeans_txs_addrs_ph_dgms_gudhi()

After getting the files in the ./data/elliptic_plus_plus/process/ folder, run the following code to get the above .npz files:
```
python train\get_np.py
```
