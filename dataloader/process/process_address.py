# -*- coding: utf-8 -*-

import pandas as pd

from utils.config_utils import get_config, get_config_option
from utils.dataset_utils import read_path_csv
from utils.file_utils import absolute_path


def address_derepeat():
    """
    判断地址信息，看看去重后的数据（保留Time step，这回导致有不在一个Time的相同的address有重复的特征)
    Judge the address information, look at the data after de-weighting (retain the Time step, this time lead to have not in a Time of the same address has a duplicate feature)
    """
    path_config = get_config('path')
    addrs_features_classes = pd.read_csv(absolute_path(path_config['csv']['wallets_features_classes_combined']))
    print(addrs_features_classes.shape)  # (1268260, 58)
    # print(addrs_features_classes.drop_duplicates().shape)  # (920691, 58)
    # print(addrs_features_classes.drop("Time step", axis=1).drop_duplicates().shape)  # (822942, 57)
    addrs_features_classes_intime_norepeat = addrs_features_classes.drop_duplicates()
    addrs_features_classes_intime_norepeat.to_csv(
        absolute_path(path_config['csv']['wallets_features_classes_combined_intime_norepeat']), header=True, index=False)
    # print(addrs_features_classes_intime_norepeat.shape)  # (920691, 58)



def address_derepeat2():
    """
    判断地址信息，看看去重后的数据（去掉Time step，应该是完整的address)
    Judge the address information and look at the de-duplicated data (remove the Time step and it should be the full address)
    """
    path_config = get_config('path')
    addrs_features_classes = pd.read_csv(absolute_path(path_config['csv']['wallets_features_classes_combined']))
    print(addrs_features_classes.shape)  # (1268260, 58)
    # 去掉Time step
    addrs_features_classes = addrs_features_classes.drop("Time step", axis=1).drop_duplicates()
    print(addrs_features_classes.shape)  # (822942, 57)
    addrs_features_classes.to_csv(
        absolute_path(path_config['csv']['wallets_features_classes_combined_notime_norepeat']), header=True, index=False)


def txAddrValue_modify():
    """txAddrValue file NaN"""
    dataset_name = get_config_option("dataset", "elliptic++", "dataset_name")
    txAddr = read_path_csv(dataset_name, "TxAddrValue_edgelist")
    # 307936909,1DdNT2n,576162e11378b442c73a1d4d411230871da341585e628cafe7a6a0d666bccf04,1013719.0,2016-08-03 10:01:52 UTC,423456.0
    # 12788854,17YCkqFbrp,5f4c6ca09b547c03d759c25b0ab9752e76078fd8d5e18591a2599b070429ed77,143700.0,2017-06-18 18:00:37 UTC,471845.0
    # 73448434,13u4o8S9dnyH,da934c97b5e290d3278b71e6a9eb8f11ba7e884982ef7d76de0a8433d986e89e,997850000.0,2017-07-02 14:45:42 UTC,473866.0
    print(txAddr.info())
    # txId, output_address,
    columns_to_modify = ["txhash", "output_value", "block_timestamp", "block_number"]
    condition0 = (txAddr["txId"] == 307936909) & (txAddr["output_address"] == "1DdNT2n")
    condition1 = (txAddr["txId"] == 12788854) & (txAddr["output_address"] == "17YCkqFbrp")
    condition2 = (txAddr["txId"] == 73448434) & (txAddr["output_address"] == "13u4o8S9dnyH")
    condition3 = (txAddr["txId"] == 100058343) & (txAddr["output_address"] == "16v3siHxKkBxab")
    condition4 = (txAddr["txId"] == 3482066) & (txAddr["output_address"] == "1MbT66ggzGitaRnzMW")
    modify_values_0 = ["576162e11378b442c73a1d4d411230871da341585e628cafe7a6a0d666bccf04",1013719.0,"2016-08-03 10:01:52 UTC",423456.0]
    modify_values_1 = ["5f4c6ca09b547c03d759c25b0ab9752e76078fd8d5e18591a2599b070429ed77",143700.0,"2017-06-18 18:00:37 UTC",471845.0]
    modify_values_2 = ["da934c97b5e290d3278b71e6a9eb8f11ba7e884982ef7d76de0a8433d986e89e",997850000.0,"2017-07-02 14:45:42 UTC",473866.0]
    modify_values_3 = ["394c85332cd7d0ec059a1a7b9bfda1a294b7ab6629c35f19475582f726f44d00",1500000.0,"2016-09-25 23:46:30 UTC",431529.0]
    modify_values_4 = ["c8351252169ec5fd97fd598297b057e505527443548c145e1239ebdf0304de21",437804.0,"2017-08-25 01:24:10 UTC",481924.0]
    # 修改满足条件的行的指定列的值
    txAddr.loc[condition0, columns_to_modify] = modify_values_0
    txAddr.loc[condition1, columns_to_modify] = modify_values_1
    txAddr.loc[condition2, columns_to_modify] = modify_values_2
    txAddr.loc[condition3, columns_to_modify] = modify_values_3
    txAddr.loc[condition4, columns_to_modify] = modify_values_4
    print(txAddr.loc[condition0, :])
    print(txAddr.loc[condition1, :])
    print(txAddr.loc[condition2, :])
    print(txAddr.loc[condition3, :])
    print(txAddr.loc[condition4, :])
    txAddr.to_csv(
        absolute_path(get_config_option("path", dataset_name, "TxAddrValue_edgelist")), header=True, index=False)




if __name__ == '__main__':
    # address_derepeat()
    # address_derepeat2()
    txAddrValue_modify()


