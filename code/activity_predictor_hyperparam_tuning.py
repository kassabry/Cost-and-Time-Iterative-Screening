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
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, GroupShuffleSplit
import matplotlib.pyplot as plt
import argparse
import sys
import os
import optuna
from functools import partial
import tracemalloc
import time

def get_train_target(train_df, encoding_length, target_name='Keck_Pria_AS_Retest'):
    # Get the fingerprint rows and target as separate dfs
    feature_columns = [f'pos_{i+1}' for i in range(encoding_length)]
    train_x = pd.DataFrame(train_df[feature_columns].values, columns=feature_columns)
    train_y = np.array(train_df[target_name])
    
    return train_x, train_y

def stratified_group_split(df, group_col, target_col, test_size=0.2, random_state=42, n_bins=5):
    """
    Split by groups while stratifying based on group-level target distribution.
    """
    # Compute cluster-level statistics
    cluster_stats = df.groupby(group_col)[target_col].agg(['mean', 'size']).reset_index()
    
    # For classification: use majority class
    cluster_labels = df.groupby(group_col)[target_col].apply(lambda x: x.mode().iloc[0]).values
    
    clusters = cluster_stats[group_col].values
    
    # Stratified split at cluster level
    train_clusters, test_clusters = train_test_split(
        clusters,
        test_size=test_size,
        stratify=cluster_labels,
        random_state=random_state
    )
    
    train_df = df[df[group_col].isin(train_clusters)]
    test_df = df[df[group_col].isin(test_clusters)]
    
    return train_df, test_df

def objective_chemprop(trial, filename, training_filename, smiles_col, target_col, seed):

    ## Initialize memory and time tracking
    tracemalloc.start()
    start_time = time.perf_counter()
    ## Checkpointing
    if((time.perf_counter() - original_time) > 234000):
        sys.exit(85)

    # Sample hyperparameters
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

    # Build model
    mp = BondMessagePassing(d_h=d_h, depth=depth, dropout=dropout)
    agg = MeanAggregation()
    ffn = BinaryClassificationFFN(n_tasks=1, input_dim = d_h, hidden_dim=ffn_hidden, 
                                   n_layers=ffn_layers, dropout=dropout)
    model = MPNN(message_passing=mp, agg=agg, predictor=ffn,
                 warmup_epochs=warmup_epochs, init_lr = init_lr,
                batch_norm=True, max_lr=max_lr)
    ## Getting the data -- combining the full and training because we split with KFold
    full_dataset = pd.read_csv(filename, header=0)
    if(training_filename != None):
        training_dataset = pd.read_csv(training_filename, header=0)
        full_dataset = pd.concat([full_dataset, training_dataset]).reset_index(drop=True)
    
    training_df, testing_df = stratified_group_split(full_dataset, group_col='Cluster', target_col=target_col, 
                                                     test_size=0.2, random_state=seed)
    
    chemprop_model = ChempropObject(smiles_column=smiles_col,
                                        target_column=target_col,
                                        random_seed=seed,
                                        max_epochs=max_epochs,
                                        model=model)
    chemprop_model.train_model(training_df, batch_size=batch_size)

    y_preds = chemprop_model.predict(testing_df)
    ap = average_precision_score(testing_df[target_col].values, y_preds)

    time_elapsed = time.perf_counter() - start_time
    _ , peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    trial.set_user_attr('apr_score', ap)
    trial.set_user_attr('time_elapsed_seconds', time_elapsed)
    trial.set_user_attr('peak_memory_mb', peak_memory / 1024 / 1024)
    print('\n\n')

    return ap

    # kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    # y = full_dataset[target_col]

    # ## Precision Recall Scores
    # pr_scores = []

    # for i, (train_index, test_index) in enumerate(kf.split(full_dataset, y)):
        
    #     print(f'K-Fold: {i}')
    #     chemprop_model = ChempropObject(smiles_column=smiles_col,
    #                                     target_column=target_col,
    #                                     random_seed=seed,
    #                                     max_epochs=max_epochs,
    #                                     model=model)
    #     #chemprop_model.train_model(training_dataset)
    #     training_df = full_dataset.iloc[train_index].reset_index(drop=True)
    #     val_df = full_dataset.iloc[test_index].reset_index(drop=True)

    #     chemprop_model.train_model(training_df, batch_size=batch_size)

    #     y_preds = chemprop_model.predict(val_df)

    #     ap = average_precision_score(val_df[target_col].values, y_preds)
    #     pr_scores.append(ap)
    
    # apr = sum(pr_scores) / len(pr_scores)
    
    # time_elapsed = time.perf_counter() - start_time
    # _ , peak_memory = tracemalloc.get_traced_memory()
    # tracemalloc.stop()

    # trial.set_user_attr('pr_scores', pr_scores)
    # trial.set_user_attr('apr_score', apr)
    # trial.set_user_attr('time_elapsed_seconds', time_elapsed)
    # trial.set_user_attr('peak_memory_mb', peak_memory / 1024 / 1024)
    
    # return apr

def objective_rf(trial, filename, training_filename, smiles_col, target_col, seed):

    tracemalloc.start()
    start_time = time.perf_counter()

    if((time.perf_counter() - original_time) > 234000):
        sys.exit(85)

    fp_length = 1024

    params = {
        'n_estimators': trial.suggest_categorical('n_estimators', [2000, 2500, 3000, 3500, 4000, 5000,6000, 7500, 8500, 10000]),
        'max_depth': trial.suggest_int('max_depth', 5, 50),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
        'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2']),
        'class_weight': 'balanced',
        'criterion' : trial.suggest_categorical('criterion', ['gini', 'entropy', 'log_loss']),
        'n_jobs': -1,
        #'verbose' : 1,
    }

    ## Getting the data -- combining the full and training because we split with KFold
    full_dataset = pd.read_csv(filename, header=0)
    if(training_filename != None):
        training_dataset = pd.read_csv(training_filename, header=0)
        full_dataset = pd.concat([full_dataset, training_dataset]).reset_index(drop=True)

    training_df, testing_df = stratified_group_split(full_dataset, group_col='Cluster', target_col=target_col, 
                                                     test_size=0.2, random_state=seed)
    
    train_x, train_y = get_train_target(training_df, fp_length, target_col)
    print('Initializing the Random Forest.')
    ## Initialize the RF with model parameters
    rf = RandomForestClassifier(**params)
    print('Fitting the Random Forest.')
    rf.fit(train_x.values, train_y)

    print('Predicting with Random Forest. ')
    try:
        preds = rf.predict_proba(testing_df[[f'pos_{i+1}' for i in range(fp_length)]].values)[:, 1]
    except:
        print('No positive values. Prediction is inaccurate. ')
        preds = rf.predict_proba(testing_df[[f'pos_{i+1}' for i in range(fp_length)]].values)[:, 0]

    ap = average_precision_score(testing_df[target_col].values, preds)

    time_elapsed = time.perf_counter() - start_time
    _ , peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    trial.set_user_attr('apr_score', ap)
    trial.set_user_attr('time_elapsed_seconds', time_elapsed)
    trial.set_user_attr('peak_memory_mb', peak_memory / 1024 / 1024)

    print('\n\n')

    return ap
    
    # kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    # y = full_dataset[target_col]

    # ## Precision Recall Scores
    # pr_scores = []

    # for i, (train_index, test_index) in enumerate(kf.split(full_dataset, y)):
        
    #     print(f'K-Fold: {i}')

    #     training_df = full_dataset.iloc[train_index].reset_index(drop=True)
    #     val_df = full_dataset.iloc[test_index].reset_index(drop=True)

    #     train_x, train_y = get_train_target(training_df, fp_length, target_col)
    #     print('Initializing the Random Forest.')
    #     ## Initialize the RF with model parameters
    #     rf = RandomForestClassifier(**params)
    #     print('Fitting the Random Forest.')
    #     rf.fit(train_x.values, train_y)

    #     print('Predicting with Random Forest. ')
    #     try:
    #         preds = rf.predict_proba(val_df[[f'pos_{i+1}' for i in range(fp_length)]].values)[:, 1]
    #     except:
    #         print('No positive values. Prediction is inaccurate. ')
    #         preds = rf.predict_proba(val_df[[f'pos_{i+1}' for i in range(fp_length)]].values)[:, 0]

    #     ap = average_precision_score(val_df[target_col].values, preds)
    #     pr_scores.append(ap)
    
    # apr = sum(pr_scores) / len(pr_scores)
    
    # time_elapsed = time.perf_counter() - start_time
    # _ , peak_memory = tracemalloc.get_traced_memory()
    # tracemalloc.stop()

    # trial.set_user_attr('pr_scores', pr_scores)
    # trial.set_user_attr('apr_score', apr)
    # trial.set_user_attr('time_elapsed_seconds', time_elapsed)
    # trial.set_user_attr('peak_memory_mb', peak_memory / 1024 / 1024)
    
    # return apr

def checkpoint_callback(study, trial):
    if trial.number % 10 == 0:  # every 50 trials
        df = study.trials_dataframe()
        df.to_csv(f"checkpoint_trial_{trial.number}.csv", index=False)
        print(f"Checkpoint saved at trial {trial.number}")

##  python activity_predictor_hyperparam_tuning.py --predictor chemprop --filename ../data/bt_cluster/AID_881.csv --training_file ../data/fp_training_assays/AID_881.csv --output ../hyperparam_tuning/ --trials 5 --seed 7926
##  python activity_predictor_hyperparam_tuning.py --predictor rf --filename ../data/fp_assays/AID_881.csv --training_file ../data/fp_training_assays/AID_881.csv --output ../hyperparam_tuning/ --trials 5 --seed 7926

## python activity_predictor_hyperparam_tuning.py --predictor chemprop --filename ../data/bt_clusters/cutoff_0.35/AID_881.csv --output ../hyperparam_tuning/bt_clusters/ --trials 10 --seed 7926
## python activity_predictor_hyperparam_tuning.py --predictor rf --filename ../data/bt_clusters/cutoff_0.35/AID_881.csv --output ../hyperparam_tuning/bt_clusters/ --trials 5 --seed 7926

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--predictor', action='store', dest='predictor', required=True, default='chemprop')

    parser.add_argument('--filename', action='store', dest='filename', required=False, default=None)
    parser.add_argument('--training_file', action='store', dest='training', required=False, default=None)
    parser.add_argument('--output', action='store', dest='output', required=False, default=None)

    parser.add_argument('--trials', action='store', dest='trial_count', required=False, default=50)

    parser.add_argument('--smiles_col', action='store', dest='smiles_col', required=False, default='PUBCHEM_EXT_DATASOURCE_SMILES')
    parser.add_argument('--target_col', action='store', dest='target_col', required=False, default='PUBCHEM_ACTIVITY_OUTCOME')
    parser.add_argument('--seed', action='store', dest='seed', required=False, default=0)
    parser.add_argument('--use_sql', default=True, type=bool)


    given_args = parser.parse_args()

    predictor = given_args.predictor

    filename = given_args.filename
    training_file = given_args.training
    output = given_args.output

    trial_count = int(given_args.trial_count)

    smiles_col = given_args.smiles_col
    target_col = given_args.target_col
    seed = int(given_args.seed)
    use_sql = given_args.use_sql

    dataset= pd.read_csv(filename, header=0)
    dataset_precision = np.mean(dataset[target_col])

    if(predictor == 'chemprop'):

        original_time = time.perf_counter()
        aid = filename.split('/')[-1].split('.')[0]

        os.makedirs(f'{output}/{aid}/', exist_ok=True)

        # checkpoint_folder = f'{output}/{aid}/checkpoints/'
        # os.makedirs(checkpoint_folder, exist_ok=True)
        if(use_sql):
            study = optuna.create_study(
                study_name = f'{aid}_chemprop',
                storage = f'sqlite:///{aid}_chemprop.db',
                direction='maximize',
                load_if_exists=True,
                )
        else:
            study = optuna.create_study(direction='maximize')

        objective = partial(
                        objective_chemprop,
                        filename=filename,
                        training_filename=training_file,
                        smiles_col=smiles_col,
                        target_col=target_col,
                        seed=seed
                    )
        
        study.optimize(objective, n_trials = trial_count, callbacks=[checkpoint_callback])
        study_results = study.trials_dataframe()

        study_results.to_csv(f'{output}/{aid}/hyperparams_chemprop.csv', index=False)
        
        with open(f'{output}/{aid}/dataset_precision.txt', 'a+') as file:
            file.write(f'The Positive Rate for {aid} is {dataset_precision} \n')


        elapsed_time = time.perf_counter() - original_time

        print(f'Total Study time: {elapsed_time} s - {elapsed_time / 60} min - {elapsed_time / 60 / 60} hours')

    elif(predictor == 'rf'):
        original_time = time.perf_counter()
        aid = filename.split('/')[-1].split('.')[0]

        os.makedirs(f'{output}/{aid}/', exist_ok=True)

        if(use_sql):
            study = optuna.create_study(
                    study_name = f'{aid}_rf',
                    storage = f'sqlite:///{aid}_rf.db',
                    direction='maximize',
                    load_if_exists=True,
            )
        else:
            study = optuna.create_study(direction='maximize')

        objective = partial(
                        objective_rf,
                        filename=filename,
                        training_filename=training_file,
                        smiles_col=smiles_col,
                        target_col=target_col,
                        seed=seed
                    )
        
        study.optimize(objective, n_trials = trial_count, callbacks=[checkpoint_callback])
        study_results = study.trials_dataframe()

        study_results.to_csv(f'{output}/{aid}/hyperparams_rf.csv', index=False)

        with open(f'{output}/{aid}/dataset_precision.txt', 'a+') as file:
            file.write(f'The Positive Rate for {aid} is {dataset_precision} \n')

        elapsed_time = time.perf_counter() - original_time

        print(f'Total Study time: {elapsed_time} s - {elapsed_time / 60} min - {elapsed_time / 60 / 60} hours')
