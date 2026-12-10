'''

This python code was used in an initial experiment exploring how different pruning amounts for the Bayesian optimizer affected the end results. 
The results were not used in the main experiment.  

USAGE:

    python aggregate_oversample.py --directory DIRECTORY --pruning TRUE/FALSE

    '''


import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter, defaultdict
import shutil
import matplotlib as mpl
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
import math
from pipeline_utils import *
import sys
import argparse
from pandas.errors import DtypeWarning
import warnings

warnings.simplefilter(action='ignore', category=DtypeWarning)


def parse_filename_components(filename):
    """
    Parse filename to extract AID, seed, and optionally oversample amount.
    
    Handles formats:
    - AID_(Number)_(Seed) -> returns (AID_Number, Seed, None)
    - AID_(Number)_(Seed)_(Oversample) -> returns (AID_Number, Seed, Oversample)
    """
    parts = filename.split('_')
    
    # Basic format: AID_Number_Seed or AID_Number_Seed_Oversample
    if len(parts) >= 3:
        aid_number = '_'.join(parts[0:2])  # AID_Number
        seed = parts[2]
        
        # Check if there's an oversample amount
        if len(parts) >= 4:
            oversample = parts[3]
            # Verify it looks like a number (oversample amount)
            try:
                int(oversample)
                return aid_number, seed, oversample
            except ValueError:
                # Not a number, might be part of a different naming scheme
                return aid_number, seed, None
        else:
            return aid_number, seed, None
    
    return None, None, None


def get_aid_seed_oversample(directory_name):
    """
    Extract AID_seed identifier and oversample amount from directory name.
    Returns (aid_seed_key, oversample_amount)
    
    Handles format: AID_Number_Seed_X_Oversample_baseline
    Example: AID_1454_1526549_0_1000_random
    - AID_1454_1526549 is the aid_seed_key
    - 1000 is the oversample amount
    - 0 is some other parameter we don't need to track separately
    """
    parts = directory_name.split('_')
    
    # Find where the baseline name starts (bandit, knapsack, random, greedy)
    baseline_keywords = ['bandit', 'knapsack', 'random', 'greedy']
    baseline_idx = None
    
    for i, part in enumerate(parts):
        if any(keyword in part.lower() for keyword in baseline_keywords):
            baseline_idx = i
            break
    
    if baseline_idx is None:
        # No baseline keyword found - might be a non-baseline directory
        aid_seed = '_'.join(parts[:3]) if len(parts) >= 3 else '_'.join(parts)
        return aid_seed, 'none'
    
    # Parts before baseline keyword are: AID, Number, Seed, X, Oversample
    # Index:                              0     1       2    3    4
    prefix_parts = parts[:baseline_idx]
    
    # We expect at least 5 parts before the baseline: AID, Number, Seed, X, Oversample
    if len(prefix_parts) >= 5:
        # Oversample is at index 4 (the 5th element)
        try:
            int(prefix_parts[4])  # Verify it's numeric
            aid_seed = '_'.join(prefix_parts[:3])  # AID_Number_Seed
            oversample = prefix_parts[4]
            return aid_seed, oversample
        except ValueError:
            pass
    
    # Fallback: try index 3 for backwards compatibility with shorter formats
    if len(prefix_parts) >= 4:
        try:
            int(prefix_parts[3])
            aid_seed = '_'.join(prefix_parts[:3])
            oversample = prefix_parts[3]
            return aid_seed, oversample
        except ValueError:
            pass
    
    # No oversample or invalid format
    aid_seed = '_'.join(prefix_parts[:3]) if len(prefix_parts) >= 3 else '_'.join(prefix_parts)
    return aid_seed, 'none'


def extract_oversample_from_fname(fname):
    """
    Extract oversample amount from fname.
    
    fname format: AID_Number_Seed_X_Oversample_baseline
    Example: AID_1454_1526549_0_1000_random -> returns '1000'
    """
    return get_aid_seed_oversample(fname)[1]


def count_unique_retrieved(dataframe, target_name, smiles_column='PUBCHEM_EXT_DATASOURCE_SMILES'):
    ''' Count the unique actives retrieved using the canonical smiles'''
    unique_pos_retrieved = []
    total_unique_retrieved = []

    total_canon_dataframe = pd.DataFrame()

    ## Canonicalize the SMILES
    canon_dataframe = canonicalize_smiles(dataframe, smiles_column)

    for i in range(int(max(dataframe['Iteration']) + 1)):
        ## Grab by iteration
        iteration_df = canon_dataframe[canon_dataframe['Iteration'] == i]
        ## Drop the non-canon smiles
        non_na_iteration_df = iteration_df.dropna(subset=['Canon_SMILES'])
        non_na_iteration_df.sort_values(by=[target_name], ascending=False, inplace=True)

        non_na_iteration_df.drop_duplicates(subset=['Canon_SMILES'], keep='first')

        unique_pos_retrieved.append(sum(non_na_iteration_df[target_name]))

        total_canon_dataframe = pd.concat([total_canon_dataframe, non_na_iteration_df])
        total_unique_retrieved.append(total_canon_dataframe[target_name].cumsum().max())

    return unique_pos_retrieved


def calculate_mean_and_error(data_dict):
    """
    Calculate mean and error across different seeds for each experiment
    
    data_dict: {experiment: {seed: [counts]}}
    Returns: means and errors for each experiment
    """
    means = {}
    errors = {}
    
    for experiment, seeds_dict in data_dict.items():
        all_values = list(seeds_dict.values())
        
        if not all_values:
            continue
        
        max_len = max(len(v) for v in all_values)
        padded_values = []
        for values in all_values:
            padded = list(values) + [np.nan] * (max_len - len(values))
            padded_values.append(padded)
        
        values_array = np.array(padded_values)
        
        means[experiment] = np.nanmean(values_array, axis=0)
        errors[experiment] = np.nanstd(values_array, axis=0) / np.sqrt(np.sum(~np.isnan(values_array), axis=0))
    
    return means, errors


def get_dictionaries(value_dict, 
                     baseline_list=['Bandit', 'Bandit Unaware', 'Greedy Activity', 'Greedy Cost', 
                                    'BO + Knapsack', 'Random + Knapsack', 'BO + Knapsack (No Diversity)', 
                                    'Random + Knapsack (No Diversity)', 'BO + Random', 'Random + Random'],
                     method_list=['total', 'unique', 'mean_price', 'max_price']):
    '''Return the dictionaries for each method listed'''
    
    total_dicts = [{} for _ in method_list]
    total_cum_sum_dicts = [{} for _ in range(len(method_list) - 2)]
    
    plot_mean_dicts = [{} for _ in method_list]
    cum_sum_dicts = [{} for _ in range(len(method_list) - 2)]

    error_bar_means_dicts = [{} for _ in method_list]
    error_bar_errors_dicts = [{} for _ in method_list]
    cum_sum_means = [{} for _ in range(len(method_list) - 2)]
    cum_sum_errors = [{} for _ in range(len(method_list) - 2)]
    
    for i in range(len(baseline_list)):
        for j in range(len(method_list)):
            total_dicts[j][baseline_list[i]] = {key: count for key, count in value_dict[i].items() if method_list[j] in key}
            if method_list[j] == 'total' or method_list[j] == 'unique':
                total_cum_sum_dicts[j][baseline_list[i]] = {key: np.cumsum(count) for key, count in value_dict[i].items() if method_list[j] in key}

    for i in range(len(method_list)):
        means, errors = calculate_mean_and_error(total_dicts[i])
        error_bar_means_dicts[i] = means
        error_bar_errors_dicts[i] = errors
        if method_list[i] == 'total' or method_list[i] == 'unique':
            means, errors = calculate_mean_and_error(total_cum_sum_dicts[i])
            cum_sum_means[i] = means
            cum_sum_errors[i] = errors

    for i in range(len(method_list)):
        for j in range(len(baseline_list)):
            temp_df = pd.DataFrame({k: pd.Series(v) for k, v in total_dicts[i][baseline_list[j]].items()})
            averages = [math.ceil(i) for i in temp_df.mean(axis=1) if ~np.isnan(i)]
            plot_mean_dicts[i][baseline_list[j]] = averages
            if method_list[i] == 'total' or method_list[i] == 'unique':
                cum_sum_dicts[i][baseline_list[j]] = np.cumsum(averages)

    return plot_mean_dicts, error_bar_means_dicts, error_bar_errors_dicts, cum_sum_dicts, cum_sum_means, cum_sum_errors


def get_information(dataframe, target_name, cost_milestones, cluster_dict, cluster_column):
    ''' Calculates all the information for aggregating the information from multiple runs'''

    unique = False

    retrieved = count_retrieved(dataframe, target_name)
    if unique:
        unique_retrieved = count_unique_retrieved(dataframe=dataframe, target_name=target_name)
    else:
        unique_retrieved = []
    mean_price, max_price = get_iteration_prices(dataframe, max(dataframe['Iteration']+1))
    iteration_milestones = get_milestone_iterations(dataframe, cost_milestones)

    cluster_dict = dict(Counter(cluster_dict) + Counter(get_cluster_actives(dataframe, target_name, cluster_column)))
    most_retrieved = max(np.asarray(retrieved).cumsum())

    return retrieved, unique_retrieved, mean_price, max_price, iteration_milestones, cluster_dict, most_retrieved


def get_cluster_actives(dataframe, target_name, cluster_column):
    ''' Get the clusters where the active molecules are found for each AID '''
    positive_df = dataframe[dataframe[target_name] == 1]

    positive_clusters = dict(Counter(positive_df[cluster_column].values))
    nan_count = 0
    for key, _ in positive_clusters.items():
        if pd.isna(key):
            nan_count += 1
    positive_clusters = {(101 if pd.isna(k) else int(k)): (nan_count if pd.isna(k) else v) for k, v in positive_clusters.items()}
    return positive_clusters


def accumulate_information(dataframe, baseline_dict, iteration_dict, highest_retrieved_dict, baseline_name,
                           target_name, cost_milestones, cluster_actives, cluster_column, AID_seed):
    ''' Accumulate all the information into the respective dictionaries'''

    (
        retrieved, unique_retrieved, 
        mean_price, max_price, 
        iteration_milestones, cluster_actives, 
        most_retrieved
    ) = get_information(dataframe, target_name, cost_milestones, cluster_actives, cluster_column)
    baseline_dict[AID_seed + '_total'] = retrieved
    baseline_dict[AID_seed + '_unique'] = unique_retrieved
    baseline_dict[AID_seed + '_mean_price'] = mean_price
    baseline_dict[AID_seed + '_max_price'] = max_price

    iteration_dict[baseline_name] = iteration_milestones
    highest_retrieved_dict[baseline_name].append(most_retrieved)

    return baseline_dict, iteration_dict, cluster_actives, highest_retrieved_dict


def get_top_columns(row, threshold_pct=10):
    """Get column with max value and columns within threshold_pct of max"""
    max_val = row.max()
    max_col = row.idxmax()
    
    threshold = max_val * (1 - threshold_pct/100)
    top_cols = row[row >= threshold].index.tolist()
    
    return max_col, top_cols


def get_summary_dataframe(df, threshold_pct=10):
    results = []
    for idx in df.index:
        row = df.loc[idx].dropna()
        
        row_numeric = pd.to_numeric(row, errors='coerce').dropna()
        
        if len(row_numeric) == 0:
            continue
        
        max_val = row_numeric.max()
        max_col = row_numeric.idxmax()
        threshold = max_val * (1 - threshold_pct/100)
        
        top_data = row_numeric[row_numeric >= threshold]
        
        results.append({
            'AID': idx,
            'Max_Column': max_col,
            'Max_Value': max_val,
            'Top_Columns': top_data.index.tolist(),
            'Top_Values': top_data.to_dict()
        })
    
    results_df = pd.DataFrame(results)
    return results_df


def create_empty_baseline_dicts():
    """Create empty dictionaries for each baseline method"""
    return {
        'bandit': {},
        'bandit_unaware': {},
        'greedy_activity': {},
        'greedy_cost': {},
        'bo_knapsack': {},
        'rand_knapsack': {},
        'bo_knapsack_diversity': {},
        'rand_knapsack_diversity': {},
        'random': {},
        'double_random': {}
    }


def create_empty_highest_retrieved_dict(all_baselines):
    """Create empty highest retrieved dict for all baselines"""
    return {key: [] for key in all_baselines}


def process_and_plot_data(dict_list, all_baselines, method_list, all_iteration_milestones, 
                          cost_milestones, output_directory, suffix='', file_suffix=''):
    """
    Process dictionaries and create plots.
    suffix: Optional suffix for plot titles (e.g., ' (Oversample: 100)')
    file_suffix: Optional suffix for output filenames (e.g., '_oversample_100') - should be filesystem safe
    """
    retrieved_dict_list, mean_bars, error_bars, cum_sum_dicts, cum_sum_means, cum_sum_errors = get_dictionaries(
        dict_list, baseline_list=all_baselines, method_list=method_list
    )

    # Ensure output directory ends with /
    if not output_directory.endswith('/'):
        output_directory = output_directory + '/'
    
    # Only add charts/ if it's not already in the path (e.g., for oversample subdirectories)
    if 'by_oversample' in output_directory or output_directory.rstrip('/').endswith('charts'):
        charts_dir = output_directory
    else:
        charts_dir = output_directory + 'charts/'
    
    os.makedirs(charts_dir, exist_ok=True)
    
    max_retrieved = max([len(retrieved_dict_list[i][key]) for i in range(len(method_list)) 
                         for key in retrieved_dict_list[i].keys()] or [0])
    index_iterations = list(range(max_retrieved))

    for i in range(len(method_list)):
        if method_list[i] == 'total' or method_list[i] == 'unique':
            if method_list[i] == 'total':
                per_iteration_actives_title = f'Actives Retrieved at each Iteration{suffix}'
                total_actives_title = f'Total Actives Retrieved by Iteration{suffix}'

                per_iteration_outfile = charts_dir + f'positive_retrieved_per_iteration{file_suffix}.png'
                total_actives_outfile = charts_dir + f'total_positive_retrieved_per_iteration{file_suffix}.png'
            else:
                per_iteration_actives_title = f'Unique Actives Retrieved at each Iteration{suffix}'
                total_actives_title = f'Total Unique Actives Retrieved by Iteration{suffix}'

                per_iteration_outfile = charts_dir + f'unique_positive_retrieved_per_iteration{file_suffix}.png'
                total_actives_outfile = charts_dir + f'total_unique_positive_retrieved_per_iteration{file_suffix}.png'

            if cum_sum_dicts[i if i < len(cum_sum_dicts) else 0]:
                plot_values_with_error(cum_sum_dicts[i if i < len(cum_sum_dicts) else 0], 
                                      cum_sum_means[i if i < len(cum_sum_means) else 0], 
                                      cum_sum_errors[i if i < len(cum_sum_errors) else 0], 
                                      total_actives_outfile, index_iterations, 'Iterations', 
                                      'Number of Actives', title=total_actives_title, graph_type='bar')

            if retrieved_dict_list[i]:
                plot_values_with_error(retrieved_dict_list[i], mean_bars[i], error_bars[i], 
                                      per_iteration_outfile, index_iterations, 'Iterations', 
                                      'Number of Actives', title=per_iteration_actives_title, graph_type='bar')

        elif 'price' in method_list[i]:
            if 'max' in method_list[i]:
                max_prices_title = f'Max Prices at each Iteration{suffix}'
                max_prices_outfile = charts_dir + f'max_prices_graph{file_suffix}.png'
                if retrieved_dict_list[i]:
                    plot_values_with_error(retrieved_dict_list[i], mean_bars[i], error_bars[i], 
                                          max_prices_outfile, index_iterations, 'Iterations', 
                                          'Number of Actives', title=max_prices_title, graph_type='line')
                    plot_prices_with_milestones(retrieved_dict_list[i], all_iteration_milestones, 
                                               cost_milestones, index_iterations, 
                                               charts_dir + f'max_prices_graph{file_suffix}', 
                                               'Iterations', 'Price', 'Max', figsize=(16, 8))
            else:
                mean_prices_title = f'Mean Prices at each Iteration{suffix}'
                mean_prices_outfile = charts_dir + f'mean_prices_graph{file_suffix}.png'
                if retrieved_dict_list[i]:
                    plot_values_with_error(retrieved_dict_list[i], mean_bars[i], error_bars[i], 
                                          mean_prices_outfile, index_iterations, 'Iterations', 
                                          'Number of Actives', title=mean_prices_title, graph_type='line')
                    plot_prices_with_milestones(retrieved_dict_list[i], all_iteration_milestones, 
                                               cost_milestones, index_iterations, 
                                               charts_dir + f'mean_prices_graph{file_suffix}', 
                                               'Iterations', 'Price', 'Mean', figsize=(16, 8))

    return cum_sum_means


if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument('--directory', action='store', dest='directory', required=True)
    parser.add_argument('--cluster_column', action='store', dest='cluster_column', required=False, default='Cluster')
    parser.add_argument('--target', action='store', dest='target', required=False, default='PUBCHEM_ACTIVITY_OUTCOME')
    parser.add_argument('--pruning', action='store', dest='pruning', required=False, default='False')

    given_args = parser.parse_args()
    
    directory_path = given_args.directory
    target_name = given_args.target
    cluster_column = given_args.cluster_column

    pruning = str_to_bool(given_args.pruning)

    oversample = False
    move = False

    ## Move files
    if move:
        aid_combos = []
        for file in os.listdir(directory_path):
            combo = '_'.join(file.split('_')[0:2])
            aid_combos.append(combo)

        for aid_combo in aid_combos:
            os.makedirs(directory_path + aid_combo + '/', exist_ok=True)

        for subdir in os.listdir(directory_path):
            if subdir in aid_combos:
                continue
            else:
                combo = '_'.join(subdir.split('_')[0:2])
                shutil.copy(subdir, directory_path + combo + '/')

    ## Getting jobs that finished a large number of runs
    high_threshold = 4
    all_combos = []
    for file in os.listdir(directory_path):
        if os.path.isdir(directory_path + file):
            for fname in os.listdir(directory_path + file):
                combo = '_'.join(fname.split('_')[0:2])
                all_combos.append(combo)

    counter_combos = {key: count for key, count in Counter(all_combos).items() if count > high_threshold}
    valuable_aids = list(counter_combos.keys())

    baselines = ['bandit', 'bandit_unaware', 'knapsack', 'random', 'greedy_cost', 'greedy_activity']
    all_baselines = ['Bandit', 'Bandit Unaware', 'BO + Knapsack', 'Random + Knapsack', 
                     'BO + Knapsack (No Diversity)', 'Random + Knapsack (No Diversity)',
                     'BO + Random', 'Double Random', 'Greedy Cost', 'Greedy Activity']
    column_names = [f'iter_{i}' for i in range(25)]
    cost_milestones = [5000, 10000, 25000, 50000, 75000]

    best_methods = {}
    best_method_means = {}
    all_cluster_actives = {}
    best_threshold = 0.1

    # Track best methods by oversample amount
    best_methods_by_oversample = defaultdict(dict)
    best_method_means_by_oversample = defaultdict(dict)

    for AID in valuable_aids:
        print('##########################################')
        print(AID)
        print('##########################################\n')

        cluster_actives = {}
        highest_retrieved_dict = create_empty_highest_retrieved_dict(all_baselines)

        # Main dictionaries (aggregate across all oversample amounts)
        bandit_dict = {}
        bandit_unaware_dict = {}
        greedy_activity_dict = {}
        greedy_cost_dict = {}
        bo_knapsack_dict = {}
        rand_knapsack_dict = {}
        bo_knapsack_dict_diversity = {}
        rand_knapsack_dict_diversity = {}
        random_dict = {}
        double_random_dict = {}

        # Dictionaries organized by oversample amount
        # Structure: {oversample_amount: {baseline_name: {aid_seed_key: values}}}
        oversample_dicts = defaultdict(lambda: {
            'bandit': {},
            'bandit_unaware': {},
            'greedy_activity': {},
            'greedy_cost': {},
            'bo_knapsack': {},
            'rand_knapsack': {},
            'bo_knapsack_diversity': {},
            'rand_knapsack_diversity': {},
            'random': {},
            'double_random': {}
        })
        oversample_highest_retrieved = defaultdict(lambda: create_empty_highest_retrieved_dict(all_baselines))
        oversample_iteration_milestones = defaultdict(dict)
        oversample_cluster_actives = defaultdict(dict)

        all_iteration_milestones = {}
        
        # Track which oversample amounts we encounter
        encountered_oversamples = set()

        for directory in os.listdir(directory_path):
            if os.path.isdir(directory_path + directory) and AID in directory:
                new_dir = directory_path + '/' + directory + '/'
                AID_seed = '_'.join(directory.split('_')[:3])
                if os.path.isdir(new_dir):
                    for upper_dir in os.listdir(new_dir):
                        new_dir_path = new_dir + '/' + upper_dir + '/'
                        
                        if os.path.isdir(new_dir_path):
                            for fname in os.listdir(new_dir_path):
                                # Parse the fname to get AID_seed and oversample amount
                                aid_seed_key, oversample_amount = get_aid_seed_oversample(fname)
                                AID_seed = aid_seed_key if aid_seed_key else '_'.join(upper_dir.split('_')[:3])
                                
                                encountered_oversamples.add(oversample_amount)
                                print(f"{AID_seed} (oversample: {oversample_amount}) - {fname}")
                                if 'bandit' in fname:
                                    try:
                                        if 'unaware' in fname:
                                            temp_bandit = pd.read_csv(new_dir_path + fname + '/bandit_unaware/bo_bandit_selected_points.csv', header=0)

                                            # Aggregate
                                            bandit_unaware_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(
                                                temp_bandit, bandit_unaware_dict, all_iteration_milestones, highest_retrieved_dict, 'Bandit Unaware',
                                                target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)
                                            
                                            # By oversample
                                            oversample_dicts[oversample_amount]['bandit_unaware'], oversample_iteration_milestones[oversample_amount], \
                                            oversample_cluster_actives[oversample_amount], oversample_highest_retrieved[oversample_amount] = accumulate_information(
                                                temp_bandit, oversample_dicts[oversample_amount]['bandit_unaware'], 
                                                oversample_iteration_milestones[oversample_amount], oversample_highest_retrieved[oversample_amount], 
                                                'Bandit Unaware', target_name, cost_milestones, 
                                                oversample_cluster_actives[oversample_amount], cluster_column, AID_seed)
                                        else:
                                            temp_bandit = pd.read_csv(new_dir_path + fname + '/bandit/all_bandit.csv', header=0)

                                            bandit_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(
                                                temp_bandit, bandit_dict, all_iteration_milestones, highest_retrieved_dict, 'Bandit',
                                                target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)
                                            
                                            oversample_dicts[oversample_amount]['bandit'], oversample_iteration_milestones[oversample_amount], \
                                            oversample_cluster_actives[oversample_amount], oversample_highest_retrieved[oversample_amount] = accumulate_information(
                                                temp_bandit, oversample_dicts[oversample_amount]['bandit'], 
                                                oversample_iteration_milestones[oversample_amount], oversample_highest_retrieved[oversample_amount], 
                                                'Bandit', target_name, cost_milestones, 
                                                oversample_cluster_actives[oversample_amount], cluster_column, AID_seed)
                                    except:
                                        if 'unaware' in fname:
                                            temp_bandit = pd.read_csv(new_dir_path + fname + '/all_bandit.csv', header=0)

                                            bandit_unaware_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(
                                                temp_bandit, bandit_unaware_dict, all_iteration_milestones, highest_retrieved_dict, 'Bandit Unaware',
                                                target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)
                                            
                                            oversample_dicts[oversample_amount]['bandit_unaware'], oversample_iteration_milestones[oversample_amount], \
                                            oversample_cluster_actives[oversample_amount], oversample_highest_retrieved[oversample_amount] = accumulate_information(
                                                temp_bandit, oversample_dicts[oversample_amount]['bandit_unaware'], 
                                                oversample_iteration_milestones[oversample_amount], oversample_highest_retrieved[oversample_amount], 
                                                'Bandit Unaware', target_name, cost_milestones, 
                                                oversample_cluster_actives[oversample_amount], cluster_column, AID_seed)
                                        else:
                                            temp_bandit = pd.read_csv(new_dir_path + fname + '/all_bandit.csv', header=0)

                                            bandit_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(
                                                temp_bandit, bandit_dict, all_iteration_milestones, highest_retrieved_dict, 'Bandit',
                                                target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)
                                            
                                            oversample_dicts[oversample_amount]['bandit'], oversample_iteration_milestones[oversample_amount], \
                                            oversample_cluster_actives[oversample_amount], oversample_highest_retrieved[oversample_amount] = accumulate_information(
                                                temp_bandit, oversample_dicts[oversample_amount]['bandit'], 
                                                oversample_iteration_milestones[oversample_amount], oversample_highest_retrieved[oversample_amount], 
                                                'Bandit', target_name, cost_milestones, 
                                                oversample_cluster_actives[oversample_amount], cluster_column, AID_seed)

                                elif 'knapsack' in fname:
                                    try:
                                        temp_bo_knap = pd.read_csv(new_dir_path + fname + '/knapsack/all_bo_knapsack.csv', header=0)
                                        temp_bo_knap_diversity = pd.read_csv(new_dir_path + fname + '/knapsack/all_bo_knapsack_no_diversity.csv', header=0)
                                        temp_rand_knap = pd.read_csv(new_dir_path + fname + '/knapsack/all_rand_knapsack.csv', header=0)
                                        temp_rand_knap_diversity = pd.read_csv(new_dir_path + fname + '/knapsack/all_rand_knapsack_no_diversity.csv', header=0)
                                    except:
                                        temp_bo_knap = pd.read_csv(new_dir_path + fname + '/all_bo_knapsack.csv', header=0)
                                        temp_bo_knap_diversity = pd.read_csv(new_dir_path + fname + '/all_bo_knapsack_no_diversity.csv', header=0)
                                        temp_rand_knap = pd.read_csv(new_dir_path + fname + '/all_rand_knapsack.csv', header=0)
                                        temp_rand_knap_diversity = pd.read_csv(new_dir_path + fname + '/all_rand_knapsack_no_diversity.csv', header=0)

                                    # BO + Knapsack - Aggregate
                                    bo_knapsack_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(
                                        temp_bo_knap, bo_knapsack_dict, all_iteration_milestones, highest_retrieved_dict, 'BO + Knapsack',
                                        target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)
                                    # By oversample
                                    oversample_dicts[oversample_amount]['bo_knapsack'], oversample_iteration_milestones[oversample_amount], \
                                    oversample_cluster_actives[oversample_amount], oversample_highest_retrieved[oversample_amount] = accumulate_information(
                                        temp_bo_knap, oversample_dicts[oversample_amount]['bo_knapsack'], 
                                        oversample_iteration_milestones[oversample_amount], oversample_highest_retrieved[oversample_amount], 
                                        'BO + Knapsack', target_name, cost_milestones, 
                                        oversample_cluster_actives[oversample_amount], cluster_column, AID_seed)

                                    # BO + Knapsack (No Diversity) - Aggregate
                                    bo_knapsack_dict_diversity, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(
                                        temp_bo_knap_diversity, bo_knapsack_dict_diversity, all_iteration_milestones, highest_retrieved_dict,
                                        'BO + Knapsack (No Diversity)', target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)
                                    # By oversample
                                    oversample_dicts[oversample_amount]['bo_knapsack_diversity'], oversample_iteration_milestones[oversample_amount], \
                                    oversample_cluster_actives[oversample_amount], oversample_highest_retrieved[oversample_amount] = accumulate_information(
                                        temp_bo_knap_diversity, oversample_dicts[oversample_amount]['bo_knapsack_diversity'], 
                                        oversample_iteration_milestones[oversample_amount], oversample_highest_retrieved[oversample_amount], 
                                        'BO + Knapsack (No Diversity)', target_name, cost_milestones, 
                                        oversample_cluster_actives[oversample_amount], cluster_column, AID_seed)

                                    # Random + Knapsack - Aggregate
                                    rand_knapsack_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(
                                        temp_rand_knap, rand_knapsack_dict, all_iteration_milestones, highest_retrieved_dict, 'Random + Knapsack',
                                        target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)
                                    # By oversample
                                    oversample_dicts[oversample_amount]['rand_knapsack'], oversample_iteration_milestones[oversample_amount], \
                                    oversample_cluster_actives[oversample_amount], oversample_highest_retrieved[oversample_amount] = accumulate_information(
                                        temp_rand_knap, oversample_dicts[oversample_amount]['rand_knapsack'], 
                                        oversample_iteration_milestones[oversample_amount], oversample_highest_retrieved[oversample_amount], 
                                        'Random + Knapsack', target_name, cost_milestones, 
                                        oversample_cluster_actives[oversample_amount], cluster_column, AID_seed)

                                    # Random + Knapsack (No Diversity) - Aggregate
                                    rand_knapsack_dict_diversity, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(
                                        temp_rand_knap_diversity, rand_knapsack_dict_diversity, all_iteration_milestones, highest_retrieved_dict,
                                        'Random + Knapsack (No Diversity)', target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)
                                    # By oversample
                                    oversample_dicts[oversample_amount]['rand_knapsack_diversity'], oversample_iteration_milestones[oversample_amount], \
                                    oversample_cluster_actives[oversample_amount], oversample_highest_retrieved[oversample_amount] = accumulate_information(
                                        temp_rand_knap_diversity, oversample_dicts[oversample_amount]['rand_knapsack_diversity'], 
                                        oversample_iteration_milestones[oversample_amount], oversample_highest_retrieved[oversample_amount], 
                                        'Random + Knapsack (No Diversity)', target_name, cost_milestones, 
                                        oversample_cluster_actives[oversample_amount], cluster_column, AID_seed)

                                elif 'random' in fname:
                                    try:
                                        temp_bo_rand = pd.read_csv(new_dir_path + fname + '/random/all_bo_random.csv', header=0)
                                        temp_double_rand = pd.read_csv(new_dir_path + fname + '/random/all_double_random.csv', header=0)
                                    except:
                                        temp_bo_rand = pd.read_csv(new_dir_path + fname + '/all_bo_random.csv', header=0)
                                        temp_double_rand = pd.read_csv(new_dir_path + fname + '/all_double_random.csv', header=0)

                                    # BO + Random - Aggregate
                                    random_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(
                                        temp_bo_rand, random_dict, all_iteration_milestones, highest_retrieved_dict, 'BO + Random',
                                        target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)
                                    # By oversample
                                    oversample_dicts[oversample_amount]['random'], oversample_iteration_milestones[oversample_amount], \
                                    oversample_cluster_actives[oversample_amount], oversample_highest_retrieved[oversample_amount] = accumulate_information(
                                        temp_bo_rand, oversample_dicts[oversample_amount]['random'], 
                                        oversample_iteration_milestones[oversample_amount], oversample_highest_retrieved[oversample_amount], 
                                        'BO + Random', target_name, cost_milestones, 
                                        oversample_cluster_actives[oversample_amount], cluster_column, AID_seed)

                                    # Double Random - Aggregate
                                    double_random_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(
                                        temp_double_rand, double_random_dict, all_iteration_milestones, highest_retrieved_dict, 'Double Random',
                                        target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)
                                    # By oversample
                                    oversample_dicts[oversample_amount]['double_random'], oversample_iteration_milestones[oversample_amount], \
                                    oversample_cluster_actives[oversample_amount], oversample_highest_retrieved[oversample_amount] = accumulate_information(
                                        temp_double_rand, oversample_dicts[oversample_amount]['double_random'], 
                                        oversample_iteration_milestones[oversample_amount], oversample_highest_retrieved[oversample_amount], 
                                        'Double Random', target_name, cost_milestones, 
                                        oversample_cluster_actives[oversample_amount], cluster_column, AID_seed)

                                elif 'greedy' in fname:
                                    try:
                                        if 'activity' in fname:
                                            temp_greedy = pd.read_csv(new_dir_path + fname + '/greedy_activity/all_greedy.csv', header=0)
                                        else:
                                            temp_greedy = pd.read_csv(new_dir_path + fname + '/greedy_cost/bo_greedy_points.csv', header=0)
                                    except:
                                        temp_greedy = pd.read_csv(new_dir_path + fname + '/all_greedy.csv', header=0)

                                    if 'activity' in fname:
                                        # Aggregate
                                        greedy_activity_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(
                                            temp_greedy, greedy_activity_dict, all_iteration_milestones, highest_retrieved_dict, 'Greedy Activity',
                                            target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)
                                        # By oversample
                                        oversample_dicts[oversample_amount]['greedy_activity'], oversample_iteration_milestones[oversample_amount], \
                                        oversample_cluster_actives[oversample_amount], oversample_highest_retrieved[oversample_amount] = accumulate_information(
                                            temp_greedy, oversample_dicts[oversample_amount]['greedy_activity'], 
                                            oversample_iteration_milestones[oversample_amount], oversample_highest_retrieved[oversample_amount], 
                                            'Greedy Activity', target_name, cost_milestones, 
                                            oversample_cluster_actives[oversample_amount], cluster_column, AID_seed)
                                    else:
                                        # Aggregate
                                        greedy_cost_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(
                                            temp_greedy, greedy_cost_dict, all_iteration_milestones, highest_retrieved_dict, 'Greedy Cost',
                                            target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)
                                        # By oversample
                                        oversample_dicts[oversample_amount]['greedy_cost'], oversample_iteration_milestones[oversample_amount], \
                                        oversample_cluster_actives[oversample_amount], oversample_highest_retrieved[oversample_amount] = accumulate_information(
                                            temp_greedy, oversample_dicts[oversample_amount]['greedy_cost'], 
                                            oversample_iteration_milestones[oversample_amount], oversample_highest_retrieved[oversample_amount], 
                                            'Greedy Cost', target_name, cost_milestones, 
                                            oversample_cluster_actives[oversample_amount], cluster_column, AID_seed)

        ## Aggregate all the files from these combos into one 
        dict_list = [bandit_dict, bandit_unaware_dict, greedy_activity_dict, greedy_cost_dict,
                     bo_knapsack_dict, rand_knapsack_dict, bo_knapsack_dict_diversity, rand_knapsack_dict_diversity,
                     random_dict, double_random_dict]

        method_list = ['total', 'mean_price', 'max_price']
        output_directory = '%s/%s/' % (directory_path, AID)

        all_cluster_actives[AID] = cluster_actives
        best_methods[AID] = {key: (value if len(value) == 0 else max(value)) for key, value in highest_retrieved_dict.items()}

        # Process and plot aggregate data
        cum_sum_means = process_and_plot_data(
            dict_list, all_baselines, method_list, all_iteration_milestones,
            cost_milestones, output_directory, suffix='', file_suffix=''
        )
        
        if cum_sum_means and len(cum_sum_means) > 0 and cum_sum_means[0]:
            best_method_means[AID] = {key: (value if len(value) == 0 else max(value)) for key, value in cum_sum_means[0].items()}

        # Determine subfolder name based on pruning flag
        amount_subfolder = 'by_pruning' if pruning else 'by_oversample'
        amount_label = 'Pruning' if pruning else 'Oversample'
        
        # Process and plot data for each oversample/pruning amount
        os.makedirs(output_directory + f'charts/{amount_subfolder}/', exist_ok=True)
        
        for oversample_amt in sorted(encountered_oversamples):
            if oversample_amt == 'none':
                continue  # Skip files without oversample - they're included in aggregate
            
            print(f"  Processing {amount_label.lower()} amount: {oversample_amt}")
            
            # Build dict_list for this oversample amount
            os_dicts = oversample_dicts[oversample_amt]
            os_dict_list = [
                os_dicts['bandit'], os_dicts['bandit_unaware'], 
                os_dicts['greedy_activity'], os_dicts['greedy_cost'],
                os_dicts['bo_knapsack'], os_dicts['rand_knapsack'], 
                os_dicts['bo_knapsack_diversity'], os_dicts['rand_knapsack_diversity'],
                os_dicts['random'], os_dicts['double_random']
            ]
            
            # Check if there's actually data for this oversample amount
            has_data = any(len(d) > 0 for d in os_dict_list)
            if not has_data:
                continue
            
            os_output_dir = output_directory + f'charts/{amount_subfolder}/{amount_label.lower()}_{oversample_amt}'
            os.makedirs(os_output_dir, exist_ok=True)
            
            os_cum_sum_means = process_and_plot_data(
                os_dict_list, all_baselines, method_list, 
                oversample_iteration_milestones[oversample_amt],
                cost_milestones, os_output_dir,
                suffix=f' ({amount_label}: {oversample_amt})',
                file_suffix=f'_{amount_label.lower()}_{oversample_amt}'
            )
            
            # Track best methods by oversample
            best_methods_by_oversample[oversample_amt][AID] = {
                key: (value if len(value) == 0 else max(value)) 
                for key, value in oversample_highest_retrieved[oversample_amt].items()
            }
            
            if os_cum_sum_means and len(os_cum_sum_means) > 0 and os_cum_sum_means[0]:
                best_method_means_by_oversample[oversample_amt][AID] = {
                    key: (value if len(value) == 0 else max(value)) 
                    for key, value in os_cum_sum_means[0].items()
                }

    ## Write summary stats to files
    os.makedirs(directory_path + 'summary/', exist_ok=True)

    # Aggregate summaries
    best_methods_df = pd.DataFrame.from_dict(best_methods, orient='index')
    best_methods_means_df = pd.DataFrame.from_dict(best_method_means, orient='index')
    best_methods_df.to_csv(directory_path + 'summary/most_actives_methods_raw.csv', index=True)
    best_methods_means_df.to_csv(directory_path + 'summary/mean_actives_methods_raw.csv', index=True)
    get_summary_dataframe(best_methods_df, threshold_pct=10).to_csv(directory_path + 'summary/most_actives_methods_summary.csv', index=False)
    get_summary_dataframe(best_methods_means_df, threshold_pct=10).to_csv(directory_path + 'summary/mean_actives_methods_summary.csv', index=False)

    # Summaries by oversample/pruning amount
    summary_subfolder = 'by_pruning' if pruning else 'by_oversample'
    summary_prefix = 'pruning' if pruning else 'oversample'
    os.makedirs(directory_path + f'summary/{summary_subfolder}/', exist_ok=True)
    for oversample_amt in best_methods_by_oversample.keys():
        os_dir = directory_path + f'summary/{summary_subfolder}/{summary_prefix}_{oversample_amt}/'
        os.makedirs(os_dir, exist_ok=True)
        
        os_best_methods_df = pd.DataFrame.from_dict(best_methods_by_oversample[oversample_amt], orient='index')
        os_best_methods_df.to_csv(os_dir + 'most_actives_methods_raw.csv', index=True)
        
        if oversample_amt in best_method_means_by_oversample:
            os_means_df = pd.DataFrame.from_dict(best_method_means_by_oversample[oversample_amt], orient='index')
            os_means_df.to_csv(os_dir + 'mean_actives_methods_raw.csv', index=True)
            get_summary_dataframe(os_means_df, threshold_pct=10).to_csv(os_dir + 'mean_actives_methods_summary.csv', index=False)
        
        get_summary_dataframe(os_best_methods_df, threshold_pct=10).to_csv(os_dir + 'most_actives_methods_summary.csv', index=False)

    # Create comparison plot across oversample/pruning amounts
    if len(best_method_means_by_oversample) > 1:
        # Determine folder name and labels based on pruning flag
        if pruning:
            comparison_folder = 'pruning_comparison'
            comparison_label = 'Pruning'
        else:
            comparison_folder = 'oversample_comparison'
            comparison_label = 'Oversample'
        
        print(f"\nCreating {comparison_label.lower()} comparison plots...")
        os.makedirs(directory_path + f'summary/{comparison_folder}/', exist_ok=True)
        
        # For each AID, create comparison across oversample/pruning amounts
        all_aids_in_oversample = set()
        for os_data in best_method_means_by_oversample.values():
            all_aids_in_oversample.update(os_data.keys())
        
        for aid in all_aids_in_oversample:
            comparison_data = {}
            for oversample_amt, os_data in best_method_means_by_oversample.items():
                if aid in os_data:
                    # Use numeric key for proper sorting (convert to int if possible)
                    try:
                        key = int(oversample_amt)
                    except (ValueError, TypeError):
                        key = oversample_amt
                    comparison_data[key] = os_data[aid]
            
            if len(comparison_data) > 1:
                # Sort by numeric key for proper legend ordering
                sorted_keys = sorted(comparison_data.keys(), key=lambda x: (isinstance(x, str), x))
                sorted_data = {k: comparison_data[k] for k in sorted_keys}
                
                comparison_df = pd.DataFrame.from_dict(sorted_data, orient='index')
                
                # Create bar plot comparing amounts
                fig, ax = plt.subplots(figsize=(14, 8))
                comparison_df.T.plot(kind='bar', ax=ax)
                ax.set_xlabel('Baseline Method')
                ax.set_ylabel('Mean Actives Retrieved')
                ax.set_title(f'{aid}: Comparison Across {comparison_label} Amounts')
                ax.legend(title=f'{comparison_label} Amount')
                plt.xticks(rotation=45, ha='right')
                plt.tight_layout()
                plt.savefig(directory_path + f'summary/{comparison_folder}/{aid}_comparison.png')
                plt.close()

    ## Clusters
    active_clusters_df = pd.DataFrame.from_dict(all_cluster_actives, orient='index').fillna(0).sort_index(axis=1)
    active_clusters_percent_df = active_clusters_df.div(active_clusters_df.sum(axis=1), axis=0) * 100
    active_clusters_df.to_csv(directory_path + 'summary/all_active_clusters.csv', index=True)
    active_clusters_percent_df.to_csv(directory_path + 'summary/all_active_clusters_percent.csv', index=True)

    os.makedirs(directory_path + 'summary/clusters/', exist_ok=True)
    
    # Only create cluster plots if we have data
    if not active_clusters_percent_df.empty and active_clusters_percent_df.shape[0] > 0:
        for N in [10, 15, 25, 50]:
            top_percent_clusters_df = active_clusters_percent_df.apply(lambda row: row.nlargest(N), axis=1)
            df_melted = top_percent_clusters_df.reset_index().melt(id_vars='index', var_name='Column', value_name='Value')

            # Only plot if we have non-empty melted data
            if not df_melted.empty and df_melted['Value'].notna().any():
                plt.figure(figsize=(14, 6))
                sns.barplot(data=df_melted, x='Column', y='Value', hue='index')
                plt.xlabel('Clusters')
                plt.ylabel('Percentage of Actives')
                plt.title('Top %s clusters selected by percent present' % N)
                if len(df_melted['index'].unique()) > 0:
                    plt.legend(title='AID')
                plt.xticks(rotation=90)
                plt.tight_layout()
                plt.savefig(directory_path + 'summary/clusters/top_%s_clusters.png' % N)
                plt.close()

        ## Plotting all the clusters
        all_clusters_df = active_clusters_percent_df.reindex(columns=list(range(102))).reset_index().melt(id_vars='index', var_name='Column', value_name='Value')
        if not all_clusters_df.empty and all_clusters_df['Value'].notna().any():
            plt.figure(figsize=(14, 6))
            sns.barplot(data=all_clusters_df, x='Column', y='Value', hue='index')
            plt.xlabel('Clusters')
            plt.ylabel('Percentage of Actives')
            plt.title('Percentage of Actives in all clusters')
            if len(all_clusters_df['index'].unique()) > 0:
                plt.legend(title='AID')
            plt.xticks(rotation=90)
            plt.tight_layout()
            plt.savefig(directory_path + 'summary/clusters/all_clusters.png')
            plt.close()
    else:
        print("\nNo cluster data available for plotting.")

    print("\nDone! Summary files and plots created.")