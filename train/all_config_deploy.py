
from utils.config_utils import get_config

dataset_name = "elliptic++"

# model.conf
model_config = get_config("model")
seed = int(model_config["all"]["seed"])
dataloader = model_config["all"]["dataloader"]
ctd = model_config['all']['ctd']
no_cuda = model_config['all']['no_cuda'] == "True"
dataloader_del_class3 = model_config['all']['dataloader_del_class3'] == "True"
n_features_contain_time_step = model_config['all']['n_features_contain_time_step'] == "True"

# dataset,conf
dataset_config = get_config("dataset")
neg_pos_ratio = int(dataset_config[dataset_name]["neg_pos_ratio"])
time_steps = int(dataset_config[dataset_name]["time_steps"])
train_test_ratio = int(dataset_config[dataset_name]["train_test_ratio"])


