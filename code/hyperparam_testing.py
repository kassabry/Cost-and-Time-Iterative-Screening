import numpy as np
import pandas as pd
from scipy.stats import norm
import random
from tqdm import tqdm
from sklearn.ensemble import RandomForestClassifier
import numpy as np
from sklearn.model_selection import train_test_split
from itertools import cycle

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
from sklearn.metrics import precision_recall_curve, average_precision_score, PrecisionRecallDisplay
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

def plot_pr_curves( param_curves, output_dir, true_rates):
    ### Plot the curves
    colors = cycle(["darkorange", "cornflowerblue"])

    for key, value in param_curves.items():
        
        os.makedirs(f'{output_dir}/{key}/', exist_ok=True)

        for inner_key, inner_value in value.items():
            
            _, ax = plt.subplots(figsize=(7, 8))

            names = ['Chemprop', 'Random Forest']
            ap_scores = [pr_value[0] for pr_key, pr_value in inner_value.items()]
            precisions = [pr_value[1] for pr_key, pr_value in inner_value.items()]
            recalls = [pr_value[2] for pr_key, pr_value in inner_value.items()]

            # thresholds = []
            for i, color in zip(range(2), colors):
                display = PrecisionRecallDisplay(
                    recall=recalls[i],
                    precision=precisions[i],
                    average_precision=ap_scores[i]
                )
                display.plot(
                    ax=ax, name=f'{names[i]}', color=color, despine=True
                )

            ax.axhline(y=true_rates[inner_key], color='black', linestyle='--', label=f'True Rate (AP = {true_rates[inner_key]})')
            handles, labels = display.ax_.get_legend_handles_labels()
            ax.legend(handles=handles, labels=labels, loc="best")
            ax.set_title(f'Precision-Recall Curve for {inner_key}')

            plt.savefig(f'{output_dir}/{key}/{inner_key}_pr_curve.png')
            plt.close()


# python hyperparam_testing.py --directory ../data/extra_assays/bt_clusters/cutoff_0.4/ --param_config_dir ../hyperparam_tuning/configs/ --output_directory ../hyperparam_tuning/analysis/

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', default=None)
    parser.add_argument('--param_config_dir', default=None)
    parser.add_argument('--output_directory', default=os.getcwd())

    parser.add_argument('--smiles_col', default='PUBCHEM_EXT_DATASOURCE_SMILES')
    parser.add_argument('--target_col', default='PUBCHEM_ACTIVITY_OUTCOME')
    parser.add_argument('--seed', default=42)

    args = parser.parse_args()

    directory = args.directory
    param_config_dir = args.param_config_dir
    output_dir = args.output_directory
    os.makedirs(output_dir, exist_ok=True)

    smiles_col = args.smiles_col
    target_col = args.target_col
    seed = args.seed

    chemprop_configs = pd.read_csv(f'{param_config_dir}/chemprop_configs.csv', header=0, index_col=0)
    forest_configs = pd.read_csv(f'{param_config_dir}/forest_configs.csv', header=0, index_col=0)

   # common_aids = chemprop_configs.index.intersection(forest_configs.index)
    common_aids = forest_configs.index

    chemprop_col_mask = [col for col in chemprop_configs.columns if 'params' in col]
    forest_col_mask = [col for col in forest_configs.columns if 'params' in col and 'criterion' not in col and 'features' not in col]

    chemprop_configs[chemprop_col_mask] = chemprop_configs[chemprop_col_mask].apply(pd.to_numeric)
    forest_configs[forest_col_mask] = forest_configs[forest_col_mask].apply(pd.to_numeric)

    extra_assays = {}
    true_rates = {}
    for file in os.listdir(directory):
        print(f'Parsing all the data for {file}...')
        print('+'*100)
        aid_no = file.split('.')[0]
        ## Read in each data file and split into training and testing
        dataframe = pd.read_csv(f'{directory}/{file}', header=0)#[:1000]
        training_df, testing_df = stratified_group_split(dataframe, group_col='Cluster', target_col=target_col, 
                                                    test_size=0.2, random_state=seed)
        train_x, train_y = get_train_target(training_df, 1024, target_col)
        #true_rate = sum(dataframe[target_col]) / len(dataframe)

        true_rates[aid_no] = sum(dataframe[target_col]) / len(dataframe)
        extra_assays[file] = {'dataframe' : dataframe, 'training_df' : training_df, 'testing_df' : testing_df, 'train_x' : train_x, 'train_y' : train_y}

    param_scores = {}
    param_curves = {}

    for index in common_aids:
        if('2417' not in index):
            continue
        print('#'*100)
        print(index)
        print('#'*100)
        # Build chemprop model
        #print(type(chemprop_configs.loc[index]['params_max_epochs']))
        mp = BondMessagePassing(d_h=chemprop_configs.loc[index]['params_d_h'], depth=chemprop_configs.loc[index]['params_depth'], dropout=chemprop_configs.loc[index]['params_dropout'])
        agg = MeanAggregation()
        ffn = BinaryClassificationFFN(n_tasks=1, input_dim = chemprop_configs.loc[index]['params_d_h'], hidden_dim=chemprop_configs.loc[index]['params_ffn_hidden'], 
                                    n_layers=chemprop_configs.loc[index]['params_ffn_layers'], dropout=chemprop_configs.loc[index]['params_dropout'])
        model = MPNN(message_passing=mp, agg=agg, predictor=ffn,
                    warmup_epochs=chemprop_configs.loc[index]['params_warmup_epochs'], init_lr = chemprop_configs.loc[index]['params_init_lr'],
                    batch_norm=True, max_lr=chemprop_configs.loc[index]['params_max_lr'])
        
        ## Build forest model
        criterion = forest_configs.loc[index]['params_criterion']
        if(criterion == 'nan'):
            criterion = 'gini'

        forest_params = {
            'n_estimators': forest_configs.loc[index]['params_n_estimators'],
            'max_depth': forest_configs.loc[index]['params_max_depth'],
            'min_samples_split': forest_configs.loc[index]['params_min_samples_split'],
            'min_samples_leaf': forest_configs.loc[index]['params_min_samples_leaf'],
            'max_features': forest_configs.loc[index]['params_max_features'],
            'class_weight': 'balanced',
            'criterion' : criterion,
            'n_jobs': -1,
            #'verbose' : 1,
        }

        aid_scores = {}
        aid_curves = {}
        
        for file in os.listdir(directory):
            aid_no = file.split('.')[0]
            print(aid_no)
            print('-'*100)
            ## Read in each data file and split into training and testing
            dataframe = pd.read_csv(f'{directory}/{file}', header=0)#[:5000]
            training_df, testing_df = stratified_group_split(dataframe, group_col='Cluster', target_col=target_col, 
                                                     test_size=0.2, random_state=seed)
            train_x, train_y = get_train_target(training_df, 1024, target_col)

            dataframe = extra_assays[file]['dataframe']
            training_df = extra_assays[file]['training_df']
            testing_df = extra_assays[file]['testing_df']
            train_x = extra_assays[file]['train_x']
            train_y = extra_assays[file]['train_y']

            ## Build both models
            chemprop_model = ChempropObject(smiles_column=smiles_col,
                                                target_column=target_col,
                                                random_seed=seed,
                                                max_epochs=int(chemprop_configs.loc[index]['params_max_epochs']),
                                                model=model)
            rf = RandomForestClassifier(**forest_params)
            
            ## Train both models
            print('Training Chemprop. ')
            chemprop_model.train_model(training_df, batch_size=int(chemprop_configs.loc[index]['params_batch_size']))
            print('Training Random Forest. ')
            rf.fit(train_x.values, train_y)

            print('Predicting with Both Models. ')
            ## Predict with both models
            y_preds_chemprop = chemprop_model.predict(testing_df)
            try:
                y_preds_rf = rf.predict_proba(testing_df[[f'pos_{i+1}' for i in range(1024)]].values)[:, 1]
            except:
                print('No positive values. Prediction is inaccurate. ')
                y_preds_rf = rf.predict_proba(testing_df[[f'pos_{i+1}' for i in range(1024)]].values)[:, 0]

            ## Get precision recall scores
            print('Calculating Precision-Recall Scores. ')
            ap_chemprop = average_precision_score(testing_df[target_col].values, y_preds_chemprop)
            ap_rf = average_precision_score(testing_df[target_col].values, y_preds_rf)
            print(f'Average Precision Scores (Chemprop - Random Forest): {ap_chemprop} - {ap_rf}')
            print(f'Average Precision Scores (Random Forest): - {ap_rf}')
            ## Get precision recall curvs
            precision_chem, recall_chem, thresholds_chem = precision_recall_curve(testing_df[target_col].values, y_preds_chemprop)
            precision_rf, recall_rf, thresholds_rf = precision_recall_curve(testing_df[target_col].values, y_preds_rf)

            aid_scores[aid_no] = {'Chemprop AP Score' : ap_chemprop, 'Random Forest AP Score' : ap_rf}
            aid_curves[aid_no] = {'chemprop' : (ap_chemprop, precision_chem, recall_chem, thresholds_chem), 'forest' : (ap_rf, precision_rf, recall_rf, thresholds_rf)}
            # aid_scores[aid_no] = {'Random Forest AP Score' : ap_rf}
            # aid_curves[aid_no] = {'forest' : (ap_rf, precision_rf, recall_rf, thresholds_rf)}

            param_scores[index] = aid_scores
            param_curves[index] = aid_curves



    print('='*100)

    #plot_pr_curves(param_curves=param_curves, output_dir=output_dir, true_rates=true_rates)

    param_scores_df = pd.DataFrame() 
    for aid, value in param_scores.items():
        aid_df = pd.DataFrame()
        aids = [key for key, _ in value.items()]
        for inner_key, inner_dict in value.items():
            aid_df = pd.concat([aid_df, pd.DataFrame.from_dict(inner_dict, orient='index').T], ignore_index=True)
        aid_df.insert(0, 'AID', aids)
        aid_df.insert(0, 'Configuration AID', aid)

        param_scores_df = pd.concat([param_scores_df, aid_df], ignore_index=True)


    #param_scores_df = pd.DataFrame.from_dict(param_scores, orient='index')
    param_scores_df.to_csv(f'{output_dir}/average_pr_scores.csv', index=False)
            


