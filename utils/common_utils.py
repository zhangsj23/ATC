# -*- coding: utf-8 -*-
from utils.config_utils import get_config_option
from utils.seed_utils import setup_seed

setup_seed(int(get_config_option("model", "all", "seed")))
import numpy as np
import pandas as pd
import torch

from train.ph_config_deploy import *

from sklearn.preprocessing import StandardScaler, MinMaxScaler, MaxAbsScaler



def get_device():
    """cuda device"""
    ctd = get_config_option("LB-GLAT", "training", "ctd")
    os.environ["CUDA_VISIBLE_DEVICES"] = ctd
    use_cuda = torch.cuda.is_available()
    device = torch.device('cuda' if use_cuda else 'cpu')
    print("Cuda Available:{}, use {}!".format(use_cuda, device))
    return device


def get_paras_num(model, name):
    total_num = sum(p.numel() for p in model.parameters())
    train_num = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {name}, Total paras number: {total_num}, Train paras number: {train_num}")
    return {'Total': total_num, 'Train': train_num}


def print_model_state_dict(model):
    # Print model's state_dict
    print("Model's state_dict:")
    for param_tensor in model.state_dict():
        print(param_tensor, "\t", model.state_dict()[param_tensor].size())


def print_optimizer_state_dict(optimizer):
    # Print optimizer's state_dict
    print("Optimizer's state_dict:")
    for var_name in optimizer.state_dict():
        print(var_name, "\t", optimizer.state_dict()[var_name])


def Z_score_scaler(data):
    """data: DataFrame ..."""
    mean = np.mean(data)
    std_dev = np.std(data)
    norm_data = (data - mean) / std_dev
    return norm_data


def sk_standard_scaler(data):
    scaler = StandardScaler()
    return scaler.fit_transform(data)


def sk_max_abs_scaler(sparse_matrix):
    scaler = MaxAbsScaler()
    scaled_sparse_matrix = scaler.fit_transform(sparse_matrix)
    scaled_sparse_matrix.data += 1  # MaxAbsScaler归一化到[-1,1]
    return scaled_sparse_matrix


def sk_min_max_scaler(data):
    scaler = MinMaxScaler()
    return scaler.fit_transform(data)


def scaler_data(data):
    if ph_lib_np.endswith("Sm"):
        data = sk_min_max_scaler(data)
    elif ph_lib_np.endswith("Sz"):
        data = sk_standard_scaler(data)
    return data

