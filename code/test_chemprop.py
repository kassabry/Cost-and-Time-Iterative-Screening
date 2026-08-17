import numpy as np
import pandas as pd
from scipy.stats import norm
import random
from tqdm import tqdm
import os
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from chemprop_wrapper import ChempropObject
from pipeline_utils import *
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import torch
import argparse
import sys
import time
import tarfile
import csv
from sklearn.metrics import PrecisionRecallDisplay

def plot_roc_curves_over_iterations(
    results_dict: dict,
    save_path: str = 'roc_over_time.png',
    title: str = 'ROC Curves Over Training Iterations'
):
    """
    Plot ROC curves from multiple methods and iterations on one figure.
    
    Args:
        results_dict: Dict mapping method names to list of result dicts.
                      Each result dict has keys 'y_true', 'probs', 'iteration'
                      Example:
                      {
                          'Chemprop': [
                              {'y_true': [...], 'probs': [...], 'iteration': 0},
                              {'y_true': [...], 'probs': [...], 'iteration': 1},
                          ],
                          'Random Forest': [
                              {'y_true': [...], 'probs': [...], 'iteration': 0},
                              {'y_true': [...], 'probs': [...], 'iteration': 1},
                          ],
                      }
        save_path: Path to save the figure
        title: Plot title
    """
    plt.figure(figsize=(12, 8))
    
    # Distinct colormaps for different methods
    colormaps = {
        0: plt.cm.Blues,      # First method - blues
        1: plt.cm.Reds,       # Second method - reds
        2: plt.cm.Greens,     # Third method - greens
        3: plt.cm.Purples,    # Fourth method - purples
        4: plt.cm.Oranges,    # Fifth method - oranges
    }
    
    # Line styles to further distinguish methods
    linestyles = ['-', '--', '-.', ':']
    
    for method_idx, (method_name, results_list) in enumerate(results_dict.items()):
        cmap = colormaps.get(method_idx, plt.cm.viridis)
        linestyle = linestyles[method_idx % len(linestyles)]
        n_iterations = len(results_list)
        
        for i, result in enumerate(results_list):
            y_true = result['y_true']
            probs = result['probs']
            iteration = result['iteration']
            
            fpr, tpr, _ = roc_curve(y_true, probs)
            auroc = roc_auc_score(y_true, probs)
            
            # Color intensity varies with iteration (darker = later)
            color = cmap(0.3 + 0.7 * (i / max(n_iterations - 1, 1)))
            
            plt.plot(
                fpr, tpr,
                color=color,
                linestyle=linestyle,
                linewidth=1.5,
                label=f'{method_name} Iter {iteration} (AUROC={auroc:.3f})'
            )
    
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    #plt.show()
    plt.close()


def plot_roc_curves_summary(
    results_dict: dict,
    iterations_to_plot: list = None,
    save_path: str = 'roc_summary.png',
    title: str = 'ROC Curve Comparison'
):
    """
    Plot only selected iterations (e.g., first and last) for cleaner comparison.
    
    Args:
        results_dict: Same format as above
        iterations_to_plot: List of iteration indices to plot. Default: [first, last]
        save_path: Path to save figure
        title: Plot title
    """
    plt.figure(figsize=(10, 8))
    
    # Colors for each method (not colormaps, just distinct colors)
    method_colors = ['tab:blue', 'tab:red', 'tab:green', 'tab:purple', 'tab:orange']
    linestyles = ['-', '--']  # Solid for first iter, dashed for last
    
    for method_idx, (method_name, results_list) in enumerate(results_dict.items()):
        color = method_colors[method_idx % len(method_colors)]
        
        # Default: first and last iteration
        if iterations_to_plot is None:
            indices = [0, len(results_list) - 1]
        else:
            indices = iterations_to_plot
        
        for i, idx in enumerate(indices):
            if idx >= len(results_list):
                continue
                
            result = results_list[idx]
            y_true = result['y_true']
            probs = result['probs']
            iteration = result['iteration']
            
            fpr, tpr, _ = roc_curve(y_true, probs)
            auroc = roc_auc_score(y_true, probs)
            
            # Vary alpha: lighter for early, darker for later
            alpha = 0.5 if i == 0 else 1.0
            linestyle = linestyles[i % len(linestyles)]
            
            plt.plot(
                fpr, tpr,
                color=color,
                linestyle=linestyle,
                linewidth=2,
                alpha=alpha,
                label=f'{method_name} Iter {iteration} (AUROC={auroc:.3f})'
            )
    
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    #plt.show()
    plt.close()


def plot_auroc_all_aids(aid_dict, output_path, title):
    ''' Plot AUROC over all aids'''

    fig, axes = plt.subplots(4, 2, figsize=(24,16))
    method_colors = ['tab:blue', 'tab:red', 'tab:green', 'tab:purple', 'tab:orange']
    markers = ['o', 's', '^', 'D', 'v']

    n_row = 0
    n_col = 0

    for aid, value_dict in aid_dict.items():

        for method_idx, (method_name, results_list) in enumerate(value_dict.items()):
            iterations = [r['iteration'] for r in results_list]
            aurocs = [roc_auc_score(r['y_true'], r['probs']) for r in results_list]
            
            color = method_colors[method_idx % len(method_colors)]
            marker = markers[method_idx % len(markers)]

            axes[n_row][n_col].plot(iterations, aurocs, color=color, marker=marker, linewidth=2,markersize=8,label=f'{method_name}')
            
        n_col += 1
        if(n_col + 1 % 2):
            n_row += 1
            n_col = 0


def plot_auroc_over_iterations(
    results_dict: dict,
    save_path: str = 'auroc_over_time.png',
    title: str = 'AUROC Over Iterations'
):
    """
    Line plot comparing AUROC progression for multiple methods.
    
    Args:
        results_dict: Same format as above
        save_path: Path to save figure
        title: Plot title
    """
    plt.figure(figsize=(10, 6))
    
    method_colors = ['tab:blue', 'tab:red', 'tab:green', 'tab:purple', 'tab:orange']
    markers = ['o', 's', '^', 'D', 'v']
    
    for method_idx, (method_name, results_list) in enumerate(results_dict.items()):
        iterations = [r['iteration'] for r in results_list]
        aurocs = [roc_auc_score(r['y_true'], r['probs']) for r in results_list]
        
        color = method_colors[method_idx % len(method_colors)]
        marker = markers[method_idx % len(markers)]
        
        plt.plot(
            iterations, aurocs,
            color=color,
            marker=marker,
            linewidth=2,
            markersize=8,
            label=f'{method_name}'
        )
    
    plt.axhline(y=0.5, color='gray', linestyle='--', label='Random')
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('AUROC', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.ylim([0.0, 1.0])
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    #plt.show()
    plt.close()


def convert_to_fps(dataset, smiles_column, target_name, fp_length=1024):
    ''' Convert SMILES to FPs '''
    fingerprint_time = time.time()

    fingerprint_df = pd.DataFrame()
    print('Converting Dataset to Fingerprints. ')
    for fp in tqdm(smiles_to_fp(dataset, smiles_column, fp_length)):
        fingerprint_df = pd.concat([fingerprint_df, string_to_dataframe_row(fp)])

    fingerprint_df = fingerprint_df.apply(pd.to_numeric)
    fingerprint_df[target_name] = dataset[target_name].values
    fingerprint_df['priceUsd'] = dataset['priceUsd'].values
    fingerprint_df[smiles_column] = dataset[smiles_column].values
    fingerprint_df['vendor'] = dataset['vendor'].values
    fingerprint_df['time_days'] = dataset['time_days'].values
    fingerprint_df.reset_index(drop=True, inplace=True)

    print('Fingerprting converting time: %s'%(time.time() - fingerprint_time))
    return fingerprint_df

def run_random_forest(rf, dataset, training_data, smiles_column, target_name, fp_length=1024):
    ''' Run the random forest to compare to Chemprop'''
    ## Convert training data to FPs
    training_fp = combine_into_fp_df(training_data, smiles_column, target_name, fp_length=fp_length, calc_smiles=True)
    train_x, train_y = get_train_target(training_fp, fp_length, target_name)
    ## Fit the random forest
    rf.fit(train_x.values, train_y)
    # Predict probability 
    try:
        preds = rf.predict_proba(dataset[[f'pos_{i+1}' for i in range(fp_length)]].values)[:, 1]
    except:
        print('No positive values. Prediction is inaccurate. ')
        preds = rf.predict_proba(dataset[[f'pos_{i+1}' for i in range(fp_length)]].values)[:, 0]

    return preds

def run_methods(filename, training_file, smiles_col, target_col, output_file='ROC_curve.png', show_image=False):
    ''' Run ChemProp and Random Forest against a given AID/Training AID '''
    training_dataset = pd.read_csv(training_file, header=0)
    full_dataset = pd.read_csv(filename, header=0)

    ## Convert to FPS
    fp_dataset = convert_to_fps(full_dataset, smiles_col, target_col)

    ## Initialize Models
    chemprop_model = ChempropObject(smiles_column=smiles_col,
                                    target_column=target_col,
                                    random_seed=42)
    rf = RandomForestClassifier(n_estimators=8000, max_features='log2', min_samples_leaf=1, class_weight='balanced', n_jobs=-1)
    
    ## Run Models
    chemprop_model.train_model(training_dataset)
    rf_preds = run_random_forest(rf, fp_dataset, training_dataset, smiles_col, target_col)

    '''Predict and Plot AUCROC'''
    y_true = full_dataset[target_col].values
    probs = chemprop_model.predict(full_dataset)

    auroc_chem = roc_auc_score(y_true, probs)
    auroc_rf = roc_auc_score(y_true, rf_preds)
    #print(f"AUROC: {auroc:.4f}")

    # Calculate Average Precision (area under PR curve) - good for imbalanced data
    #ap = average_precision_score(y_true, probs)
    #print(f"Average Precision: {ap:.4f}")
    print('Plotting the ROC curve. ')

    # Plot ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, probs)
    fpr_rf, tpr_rf, thresholds_rf = roc_curve(y_true, rf_preds)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'Chemprop (AUROC = {auroc_chem:.4f})')
    plt.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUROC = {auroc_rf:.4f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random classifier')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.savefig(output_file)
    if(show_image == True):
        plt.show()
    plt.close()

def run_batched_methods(filename, training_file, output_directory, AID, smiles_col, target_col, iteration_count = 20,
                        batch_size=100, test_amount=500, random_seed = 0, show_image=False):
    ''' Run ChemProp and Random Forest against a given AID/Training AID '''
    training_dataset = pd.read_csv(training_file, header=0)
    full_dataset = pd.read_csv(filename, header=0)

    chemprop_results = []
    rf_results = []

    ## Convert to FPS
    fp_dataset = convert_to_fps(full_dataset, smiles_col, target_col)
    fp_training_dataset = convert_to_fps(training_dataset, smiles_col, target_col)

    ## Stratify the split so that the test set is guranteed to have at least one active
    fp_dataset, test_dataset = train_test_split(
        fp_dataset, 
        test_size=test_amount, 
        random_state=random_seed, 
        stratify=fp_dataset[target_col]
    )
    fp_dataset = fp_dataset.reset_index(drop=True)
    test_dataset = test_dataset.reset_index(drop=True)

    for iteration in range(iteration_count):
        print(f'------------------ Iteration : {iteration} -------------------- \n')

        ## Initialize Models
        chemprop_model = ChempropObject(smiles_column=smiles_col,
                                        target_column=target_col,
                                        random_seed=random_seed)
        rf = RandomForestClassifier(n_estimators=8000, max_features='log2', min_samples_leaf=1, class_weight='balanced', n_jobs=-1)

        ## Train the models
        ### Chemprop
        chemprop_model.train_model(fp_training_dataset)
        ### Random Forest
        train_x, train_y = get_train_target(fp_training_dataset, 1024, target_col)
        rf.fit(train_x.values, train_y)

        ## Get predictions
        y_true = test_dataset[target_col].values
        chemprop_preds = chemprop_model.predict(test_dataset)
        print('Predicting values with Random Forest. ')
        try:
            rf_preds = rf.predict_proba(test_dataset[[f'pos_{i+1}' for i in range(1024)]].values)[:, 1]
        except:
            print('No positive values. Prediction is inaccurate. ')
            rf_preds = rf.predict_proba(test_dataset[[f'pos_{i+1}' for i in range(1024)]].values)[:, 0]

        ## Add predictions to running list

        chemprop_results.append({
            'y_true' : y_true,
            'probs' : chemprop_preds,
            'iteration' : iteration
        })
        rf_results.append({
            'y_true' : y_true,
            'probs' : rf_preds,
            'iteration' : iteration
        })

        ### Select batches to train on
        fp_batched_dataset = fp_dataset.sample(n=batch_size, random_state=random_seed)
        fp_dataset = fp_dataset.drop(fp_batched_dataset.index)
        fp_training_dataset = pd.concat([fp_training_dataset, fp_batched_dataset], ignore_index=True)

    ## Outside of the loop
    results_dict = {
        'Chemprop' : chemprop_results,
        'Random Forest' : rf_results
    }
    # Plot all ROC curves
    plot_roc_curves_over_iterations(results_dict, save_path=f'{output_directory}/all_roc_curves.png')
    
    # Plot just first and last iteration (cleaner)
    plot_roc_curves_summary(results_dict, save_path=f'{output_directory}/roc_summary.png')
    
    # Plot AUROC progression
    plot_auroc_over_iterations(results_dict, save_path=f'{output_directory}/auroc_comparison.png')

    return results_dict



### Testing
### python test_chemprop.py --filename ../data/assays_wo_fda/AID_1454.csv --training_file ../data/fda/FDA_AID_1454.csv --AID AID_1454
###### Batched
### python test_chemprop.py --directory ../data/assays_wo_fda/ --training_directory ../data/fda/ --output_directory ../rf_chemprop_tests/
###### Not Batched
### python test_chemprop.py --directory ../data/assays_wo_fda/ --training_directory ../data/fda/ --output_directory ../rf_chemprop_tests/ --use_batches False

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', action='store', dest='directory', required=False, default=None)
    parser.add_argument('--training_directory', action='store', dest='training_dir', required=False, default=None)
    parser.add_argument('--output_directory', action='store', dest='output', required=False, default=None)

    parser.add_argument('--filename', action='store',  dest='filename', required=False, default=None)
    parser.add_argument('--training_file', action='store', dest='training', required=False, default=None)
    parser.add_argument('--AID', action='store', dest='AID', required=False, default='AID_0')

    parser.add_argument('--smiles_col', action='store', dest='smiles_col', required=False, default='PUBCHEM_EXT_DATASOURCE_SMILES')
    parser.add_argument('--target_col', action='store', dest='target_col', required=False, default='PUBCHEM_ACTIVITY_OUTCOME')

    parser.add_argument('--use_batches', action='store', dest='use_batches', required=False, default='True')
    parser.add_argument('--batch_size', action='store', dest='batch_size', required=False, default=80)
    parser.add_argument('--iterations', action='store', dest='iterations', required=False, default=20)


    given_args = parser.parse_args()
    directory = given_args.directory
    output_dir = given_args.output
    training_dir = given_args.training_dir

    filename = given_args.filename
    training_file = given_args.training
    aid = given_args.AID

    smiles_col = given_args.smiles_col
    target_col = given_args.target_col

    batch_size = int(given_args.batch_size)
    use_batches = str_to_bool(given_args.use_batches)
    iteration_count = int(given_args.iterations)

    aid_results = {}

    if((filename != None) and (training_file != None)):

        run_methods(filename=filename, training_file=training_file,
                    smiles_col=smiles_col, target_col=target_col, 
                    output_file=f'{aid}.png')

    elif((directory != None) and (output_dir != None) and (training_dir != None)):

        for file in os.listdir(directory):

            AID_no = file.split('.')[0]

            print('-----------------------------------\n')
            print(f'Running {AID_no} \n')
            print('-----------------------------------\n')
            
            filename = os.path.join(directory, file)
            training_file = os.path.join(training_dir, f'FDA_{AID_no}.csv')

            aid_output = f'{output_dir}/{AID_no}/'
            os.makedirs(aid_output, exist_ok=True)

            if(use_batches == True):
                results_dict = run_batched_methods(filename=filename, training_file=training_file, 
                                    output_directory=aid_output, AID=AID_no,
                                    batch_size=batch_size, smiles_col=smiles_col,
                                    target_col=target_col, random_seed=79266545,
                                    iteration_count=iteration_count)
                aid_results[AID_no] = results_dict
            else:
                run_methods(filename=filename, training_file=training_file,
                        smiles_col=smiles_col, target_col=target_col, 
                        output_file=os.path.join(aid_output, f'{AID_no}.png'))
                
        
        ### Plot all the AIDs
        

    else:
        print('ERROR: Must choose either a filename/training file OR directory/output directory.')