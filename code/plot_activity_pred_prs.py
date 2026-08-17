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
from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import torch
import argparse
import sys
import time
import tarfile
import csv


def plot_pr_curves_over_iterations(
    results_dict: dict,
    save_path: str = 'pr_over_time.png',
    title: str = 'Precision-Recall Curves Over Training Iterations'
):
    """
    Plot Precision-Recall curves from multiple methods and iterations on one figure.
    
    Args:
        results_dict: Dict mapping method names to list of result dicts.
                      Each result dict has keys 'y_true', 'probs', 'iteration'
        save_path: Path to save the figure
        title: Plot title
    """
    plt.figure(figsize=(12, 8))
    
    # Distinct colormaps for different methods
    colormaps = {
        0: plt.cm.Blues,
        1: plt.cm.Reds,
        2: plt.cm.Greens,
        3: plt.cm.Purples,
        4: plt.cm.Oranges,
    }
    
    linestyles = ['-', '--', '-.', ':']
    
    # Calculate baseline (positive rate) from the first result
    first_result = list(results_dict.values())[0][0]
    positive_rate = np.mean(first_result['y_true'])
    
    # Track max precision for auto-scaling
    max_precision = positive_rate
    
    for method_idx, (method_name, results_list) in enumerate(results_dict.items()):
        cmap = colormaps.get(method_idx, plt.cm.viridis)
        linestyle = linestyles[method_idx % len(linestyles)]
        n_iterations = len(results_list)
        
        for i, result in enumerate(results_list):
            y_true = result['y_true']
            probs = result['probs']
            iteration = result['iteration']
            
            precision, recall, _ = precision_recall_curve(y_true, probs)
            ap = average_precision_score(y_true, probs)
            
            # Track max precision for y-axis scaling
            max_precision = max(max_precision, np.max(precision))
            
            # Color intensity varies with iteration (darker = later)
            color = cmap(0.3 + 0.7 * (i / max(n_iterations - 1, 1)))
            
            plt.plot(
                recall, precision,
                color=color,
                linestyle=linestyle,
                linewidth=1.5,
                label=f'{method_name} Iter {iteration} (AP={ap:.3f})'
            )
    
    # Random baseline = positive rate (horizontal line)
    plt.axhline(y=positive_rate, color='gray', linestyle='--', linewidth=1, 
                label=f'Random (positive rate={positive_rate:.3f})')
    
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.xlim([0.0, 1.0])
    # Auto-scale y-axis with some padding
    y_upper = min(1.0, max_precision * 1.2 + 0.02)
    plt.ylim([0.0, y_upper])
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_pr_curves_summary(
    results_dict: dict,
    iterations_to_plot: list = None,
    save_path: str = 'pr_summary.png',
    title: str = 'Precision-Recall Curve Comparison'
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
    
    method_colors = ['tab:blue', 'tab:red', 'tab:green', 'tab:purple', 'tab:orange']
    linestyles = ['-', '--']
    
    # Calculate baseline (positive rate) from the first result
    first_result = list(results_dict.values())[0][0]
    positive_rate = np.mean(first_result['y_true'])
    
    # Track max precision for auto-scaling
    max_precision = positive_rate
    
    for method_idx, (method_name, results_list) in enumerate(results_dict.items()):
        color = method_colors[method_idx % len(method_colors)]
        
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
            
            precision, recall, _ = precision_recall_curve(y_true, probs)
            ap = average_precision_score(y_true, probs)
            
            # Track max precision for y-axis scaling
            max_precision = max(max_precision, np.max(precision))
            
            alpha = 0.5 if i == 0 else 1.0
            linestyle = linestyles[i % len(linestyles)]
            
            plt.plot(
                recall, precision,
                color=color,
                linestyle=linestyle,
                linewidth=2,
                alpha=alpha,
                label=f'{method_name} Iter {iteration} (AP={ap:.3f})'
            )
    
    # Random baseline = positive rate
    plt.axhline(y=positive_rate, color='gray', linestyle='--', linewidth=1,
                label=f'Random (positive rate={positive_rate:.3f})')
    
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(loc='upper right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.xlim([0.0, 1.0])
    # Auto-scale y-axis with some padding
    y_upper = min(1.0, max_precision * 1.2 + 0.02)
    plt.ylim([0.0, y_upper])
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def plot_all_ap(full_aid_dict, output_path, title=None):

    method_colors = ['tab:blue', 'tab:red', 'tab:green', 'tab:purple', 'tab:orange']
    markers = ['o', 's', '^', 'D', 'v']
    n_rows, n_cols = 4,2
    fig, ax = plt.subplots(n_rows, n_cols, figsize=(34,16))

    plt.subplots_adjust(top=0.93, bottom=0.05, hspace=0.35, wspace=0.07)
    row_no, col_no = 0, 0

    for AID, results_dict in full_aid_dict.items():

        first_result = list(results_dict.values())[0][0]
        positive_rate = np.mean(first_result['y_true'])
        
        # Track max AP for auto-scaling
        max_ap = positive_rate

        for method_idx, (method_name, results_list) in enumerate(results_dict.items()):
            iterations = [r['iteration'] for r in results_list]
            aps = [average_precision_score(r['y_true'], r['probs']) for r in results_list]
            
            # Calculate mean AP for legend
            mean_ap = np.mean(aps)
            max_ap = max(max_ap, np.max(aps))
            
            color = method_colors[method_idx % len(method_colors)]
            marker = markers[method_idx % len(markers)]
            
            ax[row_no][col_no].plot(
                iterations, aps,
                color=color,
                marker=marker,
                linewidth=2,
                markersize=8,
                label=f'{method_name} (mean AP={mean_ap:.3f})'
            )
        
        # Random baseline = positive rate
        ax[row_no][col_no].axhline(y=positive_rate, color='gray', linestyle='--', 
                    label=f'Random (positive rate={positive_rate:.3f})')
        ax[row_no][col_no].set_title(AID, fontsize=18)

        if row_no == n_rows - 1:          # bottom row of each column
            ax[row_no][col_no].set_xlabel('Iteration', fontsize=15)
        if col_no == 0:                   # left column only
            ax[row_no][col_no].set_ylabel('Average Precision Score', fontsize=15)

        ax[row_no][col_no].grid(True, alpha=0.3)
        # Auto-scale y-axis with some padding
        # y_upper = min(1.0, max_ap * 1.2 + 0.02)
        # ax[row_no][col_no].set_ylim([0.0, y_upper])

        row_no += 1
        if row_no % n_rows == 0 and row_no != 0:
            col_no += 1
            row_no = 0

    handles, labels = next(
        (ax[r][c].get_legend_handles_labels()
        for r in range(n_rows) for c in range(n_cols)
        if ax[r][c].get_legend_handles_labels()[0]),
        ([], [])
    )
    fig.legend(
            handles, labels,
            loc='upper center',
            bbox_to_anchor=(0.5, 0.0),
            ncol=3,          # spread entries horizontally
            fontsize=16,
            frameon=True
        )

    if(title != None):
        fig.suptitle(title, fontsize=30)

    # And critically — your savefig MUST use bbox_inches='tight':
    plt.savefig(output_path, bbox_inches='tight', dpi=150)
    plt.close()
    


def plot_ap_over_iterations(
    results_dict: dict,
    save_path: str = 'ap_over_time.png',
    title: str = 'Average Precision Over Iterations'
):
    """
    Line plot comparing Average Precision progression for multiple methods.
    
    Args:
        results_dict: Same format as above
        save_path: Path to save figure
        title: Plot title
    """
    plt.figure(figsize=(10, 6))
    
    method_colors = ['tab:blue', 'tab:red', 'tab:green', 'tab:purple', 'tab:orange']
    markers = ['o', 's', '^', 'D', 'v']
    
    # Calculate baseline (positive rate) from the first result
    first_result = list(results_dict.values())[0][0]
    positive_rate = np.mean(first_result['y_true'])
    
    # Track max AP for auto-scaling
    max_ap = positive_rate
    
    for method_idx, (method_name, results_list) in enumerate(results_dict.items()):
        iterations = [r['iteration'] for r in results_list]
        aps = [average_precision_score(r['y_true'], r['probs']) for r in results_list]
        
        # Calculate mean AP for legend
        mean_ap = np.mean(aps)
        max_ap = max(max_ap, np.max(aps))
        
        color = method_colors[method_idx % len(method_colors)]
        marker = markers[method_idx % len(markers)]
        
        plt.plot(
            iterations, aps,
            color=color,
            marker=marker,
            linewidth=2,
            markersize=8,
            label=f'{method_name} (mean AP={mean_ap:.3f})'
        )
    
    # Random baseline = positive rate
    plt.axhline(y=positive_rate, color='gray', linestyle='--', 
                label=f'Random (positive rate={positive_rate:.3f})')
    
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Average Precision', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    # Auto-scale y-axis with some padding
    y_upper = min(1.0, max_ap * 1.2 + 0.02)
    plt.ylim([0.0, y_upper])
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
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

def run_methods(filename, training_file, output_file, smiles_col, target_col, aid_no, show_image=False):
    ''' Run ChemProp and Random Forest against a given AID/Training AID '''
    training_dataset = pd.read_csv(training_file, header=0)
    full_dataset = pd.read_csv(filename, header=0)[:1000]

    FINGERPRINT_COLS = [f'pos_{i}' for i in range(1, 1025)]

    if(set(FINGERPRINT_COLS).issubset(full_dataset.columns)):
        fp_dataset = full_dataset
    ## Convert to FPS
    else:
        fp_dataset = convert_to_fps(full_dataset, smiles_col, target_col)

    #fp_dataset = convert_to_fps(full_dataset, smiles_col, target_col)
    fp_training_dataset = convert_to_fps(training_dataset, smiles_col, target_col)

    fp_output_dir = '../data/fp_assays/'
    fp_dataset.to_csv(f'{fp_output_dir}/{aid_no}.csv', index=False)
    fp_training_dataset.to_csv(f'../data/fp_training_assays/{aid_no}.csv', index=False)

    print(f'Cached fingerprint file to {fp_output_dir}/{aid_no}.csv ')

    # ## Initialize Models
    chemprop_model = ChempropObject(smiles_column=smiles_col,
                                    target_column=target_col,
                                    random_seed=42)
    rf = RandomForestClassifier(n_estimators=8000, max_features='log2', min_samples_leaf=1, class_weight='balanced', n_jobs=-1)
    
    ## Run Models
    chemprop_model.train_model(training_dataset)
    rf_preds = run_random_forest(rf, fp_dataset, training_dataset, smiles_col, target_col)

    '''Predict and Plot Precision-Recall'''
    y_true = full_dataset[target_col].values
    probs = chemprop_model.predict(full_dataset)

    # Calculate Average Precision
    ap_chem = average_precision_score(y_true, probs)
    ap_rf = average_precision_score(y_true, rf_preds)
    
    # Calculate positive rate for baseline
    positive_rate = np.mean(y_true)
    
    print('Plotting the Precision-Recall curve. ')

    # Plot PR curve
    precision_chem, recall_chem, _ = precision_recall_curve(y_true, probs)
    precision_rf, recall_rf, _ = precision_recall_curve(y_true, rf_preds)

    # Calculate max precision for auto-scaling
    max_precision = max(np.max(precision_chem), np.max(precision_rf), positive_rate)

    plt.figure(figsize=(8, 6))
    plt.plot(recall_chem, precision_chem, label=f'Chemprop (AP = {ap_chem:.4f})')
    plt.plot(recall_rf, precision_rf, label=f'Random Forest (AP = {ap_rf:.4f})')
    plt.axhline(y=positive_rate, color='gray', linestyle='--', 
                label=f'Random (positive rate={positive_rate:.4f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()
    plt.xlim([0.0, 1.0])
    # Auto-scale y-axis with some padding
    y_upper = min(1.0, max_precision * 1.2 + 0.02)
    plt.ylim([0.0, y_upper])
    plt.savefig(output_file)
    if(show_image == True):
        plt.show()
    plt.close()


def run_batched_methods(filename, training_file, output_directory, AID, smiles_col, target_col, iteration_count=20,
                        batch_size=100, test_amount=500, random_seed=0, show_image=False):
    ''' Run ChemProp and Random Forest against a given AID/Training AID '''
    training_dataset = pd.read_csv(training_file, header=0)
    full_dataset = pd.read_csv(filename, header=0)

    chemprop_results = []
    rf_results = []
    FINGERPRINT_COLS = [f'pos_{i}' for i in range(1, 1025)]

    # if(FINGERPRINT_COLS in full_dataset.columns):
    #     fp_dataset = full_dataset
    # ## Convert to FPS
    # else:
    #     fp_dataset = convert_to_fps(full_dataset, smiles_col, target_col)

    # fp_training_dataset = convert_to_fps(training_dataset, smiles_col, target_col)
    # training_set_len = len(fp_training_dataset)
    fp_dataset = full_dataset
    fp_training_dataset = training_dataset
    training_set_len = len(fp_training_dataset)

    ## Stratify the split so that the test set is guaranteed to have at least one active
    fp_dataset, test_dataset = train_test_split(
        fp_dataset, 
        test_size=test_amount, 
        random_state=random_seed, 
        stratify=fp_dataset[target_col]
    )
    fp_dataset = fp_dataset.reset_index(drop=True)
    test_dataset = test_dataset.reset_index(drop=True)

    # Print test set statistics
    test_positive_rate = test_dataset[target_col].mean()
    print(f'Test set: {len(test_dataset)} samples, {test_dataset[target_col].sum()} positives ({test_positive_rate:.4f} positive rate)')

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
            'y_true': y_true,
            'probs': chemprop_preds,
            'iteration': iteration
        })
        rf_results.append({
            'y_true': y_true,
            'probs': rf_preds,
            'iteration': iteration
        })

        ### Select batches to train on
        fp_batched_dataset = fp_dataset.sample(n=batch_size, random_state=random_seed)
        fp_dataset = fp_dataset.drop(fp_batched_dataset.index)
        fp_training_dataset = pd.concat([fp_training_dataset, fp_batched_dataset], ignore_index=True)

    ## Outside of the loop
    results_dict = {
        'Chemprop': chemprop_results,
        'Random Forest': rf_results
    }
    
    # Plot all PR curves
    plot_pr_curves_over_iterations(results_dict, save_path=f'{output_directory}/all_pr_curves.png')
    
    # Plot just first and last iteration (cleaner)
    plot_pr_curves_summary(results_dict, save_path=f'{output_directory}/pr_summary.png')
    
    # Plot Average Precision progression
    plot_ap_over_iterations(results_dict, save_path=f'{output_directory}/ap_comparison.png')

    ## Save the molecules that it chose to track progress
    chosen_mols = fp_training_dataset.iloc[training_set_len:]
    chosen_mols.to_csv(f'{output_directory}/chosen_molecules.csv', index=False)

    return results_dict


### Testing
### python plot_activity_pred_prs.py --filename ../data/assays_wo_fda/AID_1454.csv --training_file ../data/fda/FDA_AID_1454.csv --AID AID_1454
###### Batched
### python plot_activity_pred_prs.py --directory ../data/main_data/non_fda/ --training_directory ../data/main_data/fda/ --output_directory ../rf_chemprop_tests/full_precision_recall/
###### Not Batched
### python plot_activity_pred_prs.py --directory ../data/assays_wo_fda/ --training_directory ../data/fda/ --output_directory ../rf_chemprop_tests/ --use_batches False

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', action='store', dest='directory', required=False, default=None)
    parser.add_argument('--training_directory', action='store', dest='training_dir', required=False, default=None)
    parser.add_argument('--output_directory', action='store', dest='output', required=False, default=None)

    parser.add_argument('--filename', action='store', dest='filename', required=False, default=None)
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

    full_aid_results = {}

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

            # fp_output_dir = '../data/fp_assays/'
            # os.makedirs(fp_output_dir, exist_ok=True)

            if(use_batches == True):
                aid_results = run_batched_methods(filename=filename, training_file=training_file, 
                                    output_directory=aid_output, AID=AID_no,
                                    batch_size=batch_size, smiles_col=smiles_col,
                                    target_col=target_col, random_seed=79266545,
                                    iteration_count=iteration_count)
                full_aid_results[AID_no] = aid_results
            else:
                run_methods(filename=filename, training_file=training_file,
                        smiles_col=smiles_col, target_col=target_col, 
                        output_file=os.path.join(aid_output, f'{AID_no}.png'), 
                        aid_no=AID_no)
                
        
        plot_all_ap(full_aid_results, output_path=f'{output_dir}/all_ap_iters.png', title='Average Precision Over Iterations')
        
    else:
        print('ERROR: Must choose either a filename/training file OR directory/output directory.')