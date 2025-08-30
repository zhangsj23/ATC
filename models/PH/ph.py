# -*- coding: utf-8 -*-

import numpy as np

from error.NoPhLibError import NoPhLibError
from models.PH.ph_gudhi import get_ph_features_gudhi
# from models.PH.ph_ripser import get_ph_features_ripser
from utils.config_utils import get_config_option, get_config
from utils.file_utils import absolute_path


def get_ph_features():
    ph_lib_np = get_config_option("model", "ph", "ph_lib_np")
    dataset_name = "elliptic++"
    if ph_lib_np.startswith("gd"):
        return get_ph_features_gudhi(dataset_name)
    else:
        raise NoPhLibError("No ph_lib.")
