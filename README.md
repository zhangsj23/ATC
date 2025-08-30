# Dimension Expansion for Learning Money Laundering Activities Hidden in Transaction Network

This is the source code of our paper titled "Dimension Expansion for Learning Money Laundering Activities Hidden in Transaction Network".
We present the PyTorch implementation of the proposed ATC model and other ablation models.


## Model
![model.png](Figures%2Fmodel.png)

## Overview
The repository is organised as follows:

- `.config/` contains the configuration files for dataset and models.
- `.data/` contains some data and the information files about the data.
- `.dataloader/` contains the preprocessing files for the data and the data loading files for models.
- `.error/` contains the custom error class files.
- `.models/` contains the implementation of ATC, such as [ph_gudhi.py](models%2FPH%2Fph_gudhi.py) and [kmeans.py](models%2Fkmeans.py).
- `.train/` contains the training startup files of the model in the experiments.
- `.utils/` contains the tool files composed of frequently used functions.

## Environment

- `python`==3.10.16
- `torch`==2.5.1+cu121
- `gudhi`==3.10.1
- `scikit-learn`==1.5.1
- `pandas`==2.2.2
- `numpy`==2.1.2

## Data

We used the Ellipse++ dataset, available at https://github.com/git-disl/EllipticPlusPlus. 
Due to space limitations, we can only provide a small portion of the data in `.data/` folder.
Please refer to the [data.md](data%2Fdata.md) file under `.data/` folder for more information about the data.


## Run

Read the [data.md](data%2Fdata.md) file before running. 
Run the following code to train the current model:
```
python train\ml\train_RF.py 
```
If you want to modify the model parameters or run other ablation models, the relevant parameters in `.config/` need to be modified.
