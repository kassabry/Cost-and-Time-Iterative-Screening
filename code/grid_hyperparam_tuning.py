import numpy as np
import pandas as pd
from scipy.stats import norm
import random
from tqdm import tqdm
from sklearn.ensemble import RandomForestClassifier
import numpy as np
from sklearn.model_selection import train_test_split

from chemprop.nn import (
    BondMessagePassing,
    MeanAggregation,
    RegressionFFN,
    BinaryClassificationFFN,
    MveFFN,
)
from chemprop.nn.transforms import UnscaleTransform
from chemprop.models import MPNN
from chemprop_wrapper import ChempropObject
from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold
import matplotlib.pyplot as plt
import argparse
import sys
import json
from dataclasses import dataclass, field, asdict
from typing import Optional, Union
import os
import optuna
from functools import partial
import tracemalloc
import time

class Config:

    def __init__(self):
        # Chemprop Parameters
        d_h = trial.suggest_categorical('d_h', [100, 200, 300, 500, 700, 1000])
        depth = trial.suggest_int('depth', 2, 6)
        ffn_hidden = trial.suggest_categorical('ffn_hidden', [100, 200, 300, 500, 700, 1000])
        ffn_layers = trial.suggest_int('ffn_layers', 1, 4)
        dropout = trial.suggest_float('dropout', 0.0, 0.4)
        init_lr = trial.suggest_float('init_lr', 1e-4, 1e-2, log=True)
        max_lr = trial.suggest_float('max_lr', 1e-4, 1e-2, log=True)
        warmup_epochs = trial.suggest_int('warmup_epochs', 1, 5)

        batch_size = trial.suggest_categorical('batch_size', [32, 64, 128])
        max_epochs = trial.suggest_categorical('max_epochs', [20, 30, 50, 75, 100])

        # Random Forest parameters
        n_estimators = trial.suggest_categorical('n_estimators', [2000, 2500, 3000, 3500, 4000, 5000,6000, 7500, 8500, 10000])
        max_depth = trial.suggest_int('max_depth', 5, 50)
        min_samples_split = trial.suggest_int('min_samples_split', 2, 20)
        min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 10)
        max_features = trial.suggest_categorical('max_features', ['sqrt', 'log2', 0.3, 0.5])
        class_weight = 'balanced'
        # criterion'  = trial.suggest_categorical('criterion', ['gini', 'entropy', 'log_loss'])
        n_jobs = -1
        verbose  = 1

    def save(self, filepath: str):
        """Save configuration to JSON file."""
        with open(filepath, 'w') as f:
            json.dump(asdict(self), f, indent=2)
    
    @classmethod
    def load(cls, filepath: str) -> 'Config':
        """Load configuration from JSON file."""
        from dataclasses import fields
        
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        # Filter out fields that have init=False (computed fields)
        init_field_names = {f.name for f in fields(cls) if f.init}
        filtered_data = {k: v for k, v in data.items() if k in init_field_names}
        
        return cls(**filtered_data)


def run_chemprop(filename, training_file, param_dict, smiles_column, target_column, random_seed):
    ''' Run a grid search of Chemprop '''
    d_h = param_dict['d_h']
    depth = param_dict['depth']
    ffn_hidden = param_dict['ffn_hidden']
    ffn_layers = param_dict['ffn_layers']
    dropout = param_dict['dropout']
    init_lr = param_dict['init_lr']
    max_lr = param_dict['max_lr']
    warmup_epochs = param_dict['warmup_epochs']

    batch_size = param_dict
    max_epochs = param_dict
    # Build model
    mp = BondMessagePassing(d_h=param_dict['d_h'], depth=param_dict['depth'], dropout=param_dict['dropout'])
    agg = MeanAggregation()
    ffn = BinaryClassificationFFN(n_tasks=1, input_dim = d_h, hidden_dim=ffn_hidden, 
                                   n_layers=ffn_layers, dropout=dropout)
    model = MPNN(message_passing=mp, agg=agg, predictor=ffn,
                 warmup_epochs=warmup_epochs, init_lr = init_lr,
                batch_norm=True, max_lr=max_lr)
    ## Getting the data -- combining the full and training because we split with KFold
    full_dataset = pd.read_csv(filename, header=0)
    training_dataset = pd.read_csv(training_file, header=0)
    full_dataset = pd.concat([full_dataset, training_dataset]).reset_index(drop=True)
    


if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', choices=['forest', 'chemprop'],  default='forest', type=str)
    parser.add_argument('--params', type=dict)

    parser.add_argument('--filename', type=str)
    parser.add_argument('--training_file', type=str)

    parser.add_argument('--smiles_column', default='PUBCHEM_EXT_DATASOURCE_SMILES', type=str)
    parser.add_argument('--target_column', default='PUBCHEM_ACTIVITY_OUTCOME', type=str)
    parser.add_argument('--seed', default=0, type=int)

    args = parser.parse_args()
    predictor = args.method
    param_dict = args.params

    filename = args.filename
    training_file = args.training_file

    smiles_col = args.smiles_column
    target_col = args.target_column
    random_seed = args.seed

    dataset= pd.read_csv(filename, header=0)
    dataset_precision = np.mean(dataset[target_col])

    if(predictor == 'chemprop'):
        d 

    elif(predictor == 'forest'):

        d