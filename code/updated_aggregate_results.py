import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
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

def count_unique_retrieved(dataframe, target_name, smiles_column = 'PUBCHEM_EXT_DATASOURCE_SMILES' ):
    ''' Count the unique actives retrieved using the canonical smiles'''
    unique_pos_retrieved = []
    total_unique_retrieved = []

    total_canon_dataframe = pd.DataFrame()

    ## Canonicalize the SMILES
    canon_dataframe = canonicalize_smiles(dataframe, smiles_column)

    for i in range(int(max(dataframe['Iteration']) + 1)):
        ## Grab by iteration
        iteration_df = canon_dataframe[canon_dataframe['Iteration'] == i]
        #print('Iteration DF: %s'%(iteration_df))
        ## Drop the non-canon smiles
        non_na_iteration_df = iteration_df.dropna(subset=['Canon_SMILES'])
        non_na_iteration_df.sort_values(by=[target_name], ascending=False, inplace=True)

        non_na_iteration_df = non_na_iteration_df.drop_duplicates(subset=['Canon_SMILES'], keep='first')

        unique_pos_retrieved.append(sum(non_na_iteration_df[target_name]))

        total_canon_dataframe = pd.concat([total_canon_dataframe, non_na_iteration_df])
        #print('Total Canon DF: %s'%(total_canon_dataframe))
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
        # Collect all lists across seeds
        all_values = list(seeds_dict.values())
        
        if not all_values:
            continue
        
        # Find max length and pad with NaN
        max_len = max(len(v) for v in all_values)
        padded_values = []
        for values in all_values:
            padded = list(values) + [np.nan] * (max_len - len(values))
            padded_values.append(padded)
        
        values_array = np.array(padded_values)

        # min_len = min(len(v) for v in all_values)
        
        # # Truncate all lists to minimum length
        # truncated_values = []
        # for values in all_values:
        #     truncated_values.append(values[:min_len])
        
        # values_array = np.array(truncated_values)
        
        # Calculate mean and standard error across seeds
        means[experiment] = np.nanmean(values_array, axis=0)
        errors[experiment] = np.nanstd(values_array, axis=0) / np.sqrt(np.sum(~np.isnan(values_array), axis=0))
    
    return means, errors


def get_dictionaries(value_dict, 
                     baseline_list=['Bandit', 'Bandit Unaware', 'Greedy Activity', 'Greedy Cost', 
                                    'BO + Knapsack', 'Random + Knapsack', 'BO + Knapsack (No Diversity)', 
                                    'Random + Knapsack (No Diversity)', 'BO + Random', 'Random + Random'] ,
                     method_list = ['total', 'unique', 'mean_price', 'max_price']):
    '''Return the dictionaries for each method listed'''
    ## retrieved_dict['Bandit] = {key: count for key, count in bandit_dict.items() if 'total' in key}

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
            if(method_list[j] == 'total' or method_list[j] == 'unique'):
                total_cum_sum_dicts[j][baseline_list[i]] = {key: np.cumsum(count) for key, count in value_dict[i].items() if method_list[j] in key}

    for i in range(len(method_list)):
        means, errors = calculate_mean_and_error(total_dicts[i])
        error_bar_means_dicts[i] = means
        error_bar_errors_dicts[i] = errors
        if(method_list[i] == 'total' or method_list[i] == 'unique'):
            means, errors = calculate_mean_and_error(total_cum_sum_dicts[i])
            cum_sum_means[i] = means
            cum_sum_errors[i] = errors

    for i in range(len(method_list)):
        for j in range(len(baseline_list)):
            temp_df = pd.DataFrame({k : pd.Series(v) for k,v in total_dicts[i][baseline_list[j]].items()})
            averages = [math.ceil(val) for val in temp_df.mean(axis=1) if ~np.isnan(val)]
            plot_mean_dicts[i][baseline_list[j]] = averages
            if(method_list[i] == 'total' or method_list[i] == 'unique'):
                cum_sum_dicts[i][baseline_list[j]] = np.cumsum(averages)

    
    return plot_mean_dicts, error_bar_means_dicts, error_bar_errors_dicts, cum_sum_dicts, cum_sum_means, cum_sum_errors

def get_information(dataframe, target_name, cost_milestones, cluster_dict, cluster_column):
    ''' Calculates all the information for aggreagating the information from multiple runs'''

    unique = False

    retrieved = count_retrieved(dataframe, target_name)
    if(unique == True):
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
    ## Merging the actives found but there was an error with cluster assignment
    nan_count = 0
    for key, _ in positive_clusters.items():
        if(pd.isna(key)):
            nan_count += 1
    positive_clusters = {(101 if pd.isna(k) else int(k)): (nan_count if pd.isna(k) else v) for k, v in positive_clusters.items()}
    return positive_clusters

def accumulate_information(dataframe, baseline_dict, iteration_dict, highest_retrieved_dict, baseline_name,
                           target_name, cost_milestones, cluster_actives, cluster_column, AID_seed):
    ''' Accumulate all the information into the respsective dictionaries'''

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

    # print(baseline_dict)
    # sys.exit()

    return baseline_dict, iteration_dict, cluster_actives, highest_retrieved_dict

def get_top_columns(row, threshold_pct=10):
    """Get column with max value and columns within threshold_pct of max"""
    max_val = row.max()
    max_col = row.idxmax()
    
    # Calculate threshold (e.g., 90% of max if threshold_pct=10)
    threshold = max_val * (1 - threshold_pct/100)
    
    # Get all columns >= threshold
    top_cols = row[row >= threshold].index.tolist()
    
    return max_col, top_cols

def get_summary_dataframe(df, threshold_pct=10):
    results = []
    for idx in df.index:
        row = df.loc[idx].dropna()
        
        # Convert to numeric, coercing errors to NaN
        row_numeric = pd.to_numeric(row, errors='coerce').dropna()
        
        if len(row_numeric) == 0:
            continue  # Skip if no numeric values
        
        max_val = row_numeric.max()
        max_col = row_numeric.idxmax()
        threshold = max_val * (1 - threshold_pct/100)
        
        top_data = row_numeric[row_numeric >= threshold]

        #top_data_dict =  {key: round(value, 2) for key, value in top_data.to_dict().items()}
        
        results.append({
            'AID': idx,
            'Max_Column': max_col,
            'Max_Value': max_val,
            'Top_Columns': top_data.index.tolist(),
            'Top_Values': top_data.to_dict()
        })
    
    results_df = pd.DataFrame(results)
    return results_df

#directory_path = 'C:/Users/ryank/Gitter_lab/prototype_pipeline/discrete_bo/first_run_outputs/'

## python updated_aggregate_results.py --directory D:/Gitter_Lab/discrete_bo/updated_pipeline_runs/varied_costs/

if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument('--directory', action='store', dest='directory', required=True)
    parser.add_argument('--cluster_column', action='store', dest='cluster_column', required=False, default='Cluster')
    parser.add_argument('--target', action='store', dest='target', required=False, default='PUBCHEM_ACTIVITY_OUTCOME')

    given_args = parser.parse_args()
    
    directory_path = given_args.directory
    target_name = given_args.target
    cluster_column = given_args.cluster_column

    oversample = False

    move = False

    ## Move files
    if(move == True):
        aid_combos = []
        for file in os.listdir(directory_path):
            combo = '_'.join(file.split('_')[0:2])
            aid_combos.append(combo)

        for aid_combo in aid_combos:
            os.makedirs(directory_path + aid_combo + '/', exist_ok=True)

        for subdir in os.listdir(directory_path):
            if(subdir in aid_combos):
                continue
            else:
                combo = '_'.join(subdir.split('_')[0:2])
                shutil.copy(subdir, directory_path + combo + '/')
    # print(aid_combos)
    # sys.exit()

    ## Getting jobs that finished a large number of runs
    high_threshold = 4
    all_combos = []
    for file in os.listdir(directory_path):
        if(os.path.isdir(directory_path + file)):
            for fname in os.listdir(directory_path + file):
                combo = '_'.join(fname.split('_')[0:2])
                all_combos.append(combo)

    counter_combos = {key: count for key, count in Counter(all_combos).items() if count > high_threshold}
    valuable_aids = list(counter_combos.keys())

    baselines = ['bandit', 'bandit_unaware', 'knapsack', 'random', 'greedy_cost', 'greedy_activity']
    # all_baselines = ['Bandit', 'Bandit Unaware', 'BO + Knapsack', 'Random + Knapsack', 'BO + Knapsack (No Diversity)','Random + Knapsack (No Diversity)' ,
    #                 'BO + Random','Double Random' ,'Greedy Cost', 'Greedy Activity']
    all_baselines = ['Bandit', 'Bandit Unaware', 'BO + Knapsack',  'BO + Knapsack (No Diversity)',
                    'BO + Random','Double Random' ,'Greedy Cost', 'Greedy Activity']
    column_names = [f'iter_{i}' for i in range(25)]
    cost_milestones = [5000,10000,25000,50000,75000]

    best_methods = {}
    best_method_means = {}
    all_cluster_actives = {}
    best_threshold = 0.1

    for AID in valuable_aids:
        print('##########################################')
        print(AID)
        print('##########################################\n')

        cluster_actives = {}
        highest_retrieved_dict = {key : [] for key in all_baselines}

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

        all_iteration_milestones = {}

        for directory in os.listdir(directory_path):
            #print(directory)
            if(os.path.isdir(directory_path + directory) and AID in directory):
                new_dir = directory_path + '/' + directory + '/'
                AID_seed = '_'.join(directory.split('_')[:3])
                if(os.path.isdir(new_dir)):
                    for upper_dir in os.listdir(new_dir):
                        new_dir_path = new_dir + '/' + upper_dir + '/'
                        #AID_seed = '_'.join(upper_dir.split('_')[:3])
                        AID_seed = '_'.join(upper_dir.split('_')[:4])
                        print(AID_seed)
                        #print(AID_seed)
                        if(os.path.isdir(new_dir_path)):
                            for fname in os.listdir(new_dir_path):
                                #print(fname)
                                if('bandit' in fname):
                                    #print(new_dir_path + fname), print(AID_seed)
                                    try:
                                        if('unaware' in fname):
                                            temp_bandit = pd.read_csv(new_dir_path + fname + '/bandit_unaware/bo_bandit_selected_points.csv', header=0)

                                            bandit_unaware_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(temp_bandit, bandit_unaware_dict, all_iteration_milestones, highest_retrieved_dict, 'Bandit Unaware', 
                                                                                                    target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)

                                            
                                        else:
                                            temp_bandit = pd.read_csv(new_dir_path + fname + '/bandit/all_bandit.csv', header=0)

                                            bandit_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(temp_bandit, bandit_dict, all_iteration_milestones, highest_retrieved_dict, 'Bandit', 
                                                                                                    target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)

                                    except:
                                        if('unaware' in fname):
                                            temp_bandit = pd.read_csv(new_dir_path + fname + '/all_bandit.csv', header=0)

                                            bandit_unaware_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(temp_bandit, bandit_unaware_dict, all_iteration_milestones, highest_retrieved_dict, 'Bandit Unaware', 
                                                                                                    target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)


                                        else:
                                            temp_bandit = pd.read_csv(new_dir_path + fname + '/all_bandit.csv', header=0)

                                            bandit_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(temp_bandit, bandit_dict, all_iteration_milestones, highest_retrieved_dict, 'Bandit', 
                                                                                                    target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)

                                elif('knapsack' in fname):
                                    try:
                                        temp_bo_knap = pd.read_csv(new_dir_path + fname + '/knapsack/all_bo_knapsack.csv', header=0)
                                        temp_bo_knap_diversity = pd.read_csv(new_dir_path + fname + '/knapsack/all_bo_knapsack_no_diversity.csv', header=0)
                                        temp_rand_knap = pd.read_csv(new_dir_path + fname + '/knapsack/all_rand_knapsack.csv', header=0)
                                        temp_rand_knap_diversity = pd.read_csv(new_dir_path + fname + '/knapsack/all_rand_knapsack_no_diversity.csv', header=0)

                                        ## BO + Knapsack
                                        bo_knapsack_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(temp_bo_knap, bo_knapsack_dict, all_iteration_milestones, highest_retrieved_dict, 'BO + Knapsack', 
                                                                                                    target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)

                                        ## BO + Knapsack (No Diversity)
                                        bo_knapsack_dict_diversity, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(temp_bo_knap_diversity, bo_knapsack_dict_diversity, all_iteration_milestones, highest_retrieved_dict, 
                                                                                                                                        'BO + Knapsack (No Diversity)', target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)

                                        ## Random + Knapsack
                                        rand_knapsack_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(temp_rand_knap, rand_knapsack_dict, all_iteration_milestones, highest_retrieved_dict, 'Random + Knapsack', 
                                                                                                    target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)

                                        ## Random + Knapsack (No Diversity)
                                        rand_knapsack_dict_diversity, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(temp_rand_knap_diversity, rand_knapsack_dict_diversity, all_iteration_milestones, highest_retrieved_dict, 'Random + Knapsack (No Diversity)', 
                                                                                                    target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)

                                        
                                    except:
                                        temp_bo_knap = pd.read_csv(new_dir_path + fname + '/all_bo_knapsack.csv', header=0)
                                        temp_bo_knap_diversity = pd.read_csv(new_dir_path + fname + '/all_bo_knapsack_no_diversity.csv', header=0)
                                        # temp_rand_knap = pd.read_csv(new_dir_path + fname + '/all_rand_knapsack.csv', header=0)
                                        # temp_rand_knap_diversity = pd.read_csv(new_dir_path + fname + '/all_rand_knapsack_no_diversity.csv', header=0)


                                        ## BO + Knapsack
                                        bo_knapsack_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(temp_bo_knap, bo_knapsack_dict, all_iteration_milestones, highest_retrieved_dict, 'BO + Knapsack', 
                                                                                                    target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)

                                        ## BO + Knapsack (No Diversity)
                                        bo_knapsack_dict_diversity, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(temp_bo_knap_diversity, bo_knapsack_dict_diversity, all_iteration_milestones, highest_retrieved_dict, 
                                                                                                                                        'BO + Knapsack (No Diversity)', target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)
                                        ## Random + Knapsack
                                        # rand_knapsack_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(temp_rand_knap, rand_knapsack_dict, all_iteration_milestones, highest_retrieved_dict, 'Random + Knapsack', 
                                        #                                                             target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)

                                        # ## Random + Knapsack (No Diversity)
                                        # rand_knapsack_dict_diversity, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(temp_rand_knap_diversity, rand_knapsack_dict_diversity, all_iteration_milestones, highest_retrieved_dict, 'Random + Knapsack (No Diversity)', 
                                        #                                                             target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)
                                        
                                elif('random' in fname):
                                    try:
                                        temp_bo_rand = pd.read_csv(new_dir_path + fname + '/random/all_bo_random.csv', header=0)
                                        temp_double_rand = pd.read_csv(new_dir_path + fname + '/random/all_double_random.csv', header=0)

                                        ## BO + Random
                                        random_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(temp_bo_rand, random_dict, all_iteration_milestones, highest_retrieved_dict, 'BO + Random', 
                                                                                                    target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)
                                        ## Double Random
                                        double_random_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(temp_double_rand, double_random_dict, all_iteration_milestones, highest_retrieved_dict, 'Double Random', 
                                                                                                    target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)

                                    except:
                                        temp_bo_rand = pd.read_csv(new_dir_path + fname + '/all_bo_random.csv', header=0)
                                        temp_double_rand = pd.read_csv(new_dir_path + fname + '/all_double_random.csv', header=0)

                                        ## BO + Random
                                        random_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(temp_bo_rand, random_dict, all_iteration_milestones, highest_retrieved_dict, 'BO + Random', 
                                                                                                    target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)

                                        ## Double Random
                                        double_random_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(temp_double_rand, double_random_dict, all_iteration_milestones, highest_retrieved_dict, 'Double Random', 
                                                                                                    target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)

                                elif('greedy' in fname):
                                    try:
                                        if('activity' in fname):
                                            temp_greedy = pd.read_csv(new_dir_path + fname + '/greedy_activity/all_greedy.csv', header=0)

                                            greedy_activity_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(temp_greedy, greedy_activity_dict, all_iteration_milestones, highest_retrieved_dict, 'Greedy Activity', 
                                                                                                    target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)


                                        else:
                                            temp_greedy = pd.read_csv(new_dir_path + fname + '/greedy_cost/bo_greedy_points.csv', header=0)

                                            greedy_cost_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(temp_greedy, greedy_cost_dict, all_iteration_milestones, highest_retrieved_dict, 'Greedy Cost', 
                                                                                                    target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)

                                    except:
                                        if('activity' in fname):
                                            temp_greedy = pd.read_csv(new_dir_path + fname + '/all_greedy.csv', header=0)

                                            greedy_activity_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(temp_greedy, greedy_activity_dict, all_iteration_milestones, highest_retrieved_dict, 'Greedy Activity', 
                                                                                                    target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)

                                        else:
                                            temp_greedy = pd.read_csv(new_dir_path + fname + '/all_greedy.csv', header=0)

                                            greedy_cost_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(temp_greedy, greedy_cost_dict, all_iteration_milestones, highest_retrieved_dict, 'Greedy Cost', 
                                                                                                    target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)

        ## Aggregate all the files from these combos into one 
                            
        # Order must exactly match all_baselines:
        # ['Bandit', 'Bandit Unaware', 'BO + Knapsack', 'BO + Knapsack (No Diversity)',
        #  'BO + Random', 'Double Random', 'Greedy Cost', 'Greedy Activity']
        dict_list = [bandit_dict, bandit_unaware_dict, bo_knapsack_dict, bo_knapsack_dict_diversity,
                    random_dict, double_random_dict, greedy_cost_dict, greedy_activity_dict]

        #method_list = ['total', 'unique', 'mean_price', 'max_price']
        method_list = ['total', 'mean_price', 'max_price']

        retrieved_dict_list, mean_bars, error_bars, cum_sum_dicts, cum_sum_means, cum_sum_errors = get_dictionaries(dict_list, baseline_list=all_baselines, method_list=method_list)
        # print(retrieved_dict_list)
        # sys.exit()

        all_cluster_actives[AID] = cluster_actives
        # try:
        best_methods[AID] = {key : (value if len(value) == 0 else max(value)) for key, value in highest_retrieved_dict.items()} #highest_retrieved_dict
        best_method_means[AID] = {key : (value if len(value) == 0 else max(value)) for key, value in cum_sum_means[0].items()}
        # except:
        #     print(highest_retrieved_dict)
        #     print(cum_sum_means[0])

        output_directory = '%s/%s/'%(directory_path, AID)
        os.makedirs(output_directory + 'charts/', exist_ok=True)
        per_iteration_actives_title = 'Actives Retrieved at each Iteration'
        total_actives_title = 'Total Actives Retrieved by Iteration'


        for i in range(len(method_list)):
            # print(retrieved_dict_list[i])
            # sys.exit()
            max_retrieved = max([len(retrieved_dict_list[i][key]) for key, value in retrieved_dict_list[i].items()])
            max_total_retrieved = max([len(retrieved_dict_list[i][key]) for key, value in retrieved_dict_list[i].items()])
            index_iterations = [i for i in range(max([max_retrieved, max_total_retrieved]))]


            if(method_list[i] == 'total' or method_list[i] == 'unique'):
                if(method_list[i] == 'total'):

                    per_iteration_actives_title = 'Actives Retrieved at each Iteration'
                    total_actives_title = 'Total Actives Retrieved by Iteration'

                    per_iteration_outfile = output_directory + '/charts/positive_retrieved_per_iteration.png'
                    total_actives_outfile = output_directory + '/charts/total_positive_retrieved_per_iteration.png'
                    plot_values_with_error(cum_sum_dicts[i], cum_sum_means[i], cum_sum_errors[i], total_actives_outfile, index_iterations, 'Iterations', 
                                        'Number of Actives', title=total_actives_title, graph_type='bar')

                    plot_values_with_error(retrieved_dict_list[i], mean_bars[i], error_bars[i], per_iteration_outfile, index_iterations, 'Iterations', 
                                        'Number of Actives', title=per_iteration_actives_title, graph_type='bar')
                else:
                    per_iteration_actives_title = 'Unique Actives Retrieved at each Iteration'
                    total_actives_title = 'Total Unique Actives Retrieved by Iteration'

                    per_iteration_outfile = output_directory + '/charts/unique_positive_retrieved_per_iteration.png'
                    total_actives_outfile = output_directory + '/charts/total_unique_positive_retrieved_per_iteration.png'

                    plot_values_with_error(cum_sum_dicts[i], cum_sum_means[i], cum_sum_errors[i], total_actives_outfile, index_iterations, 'Iterations', 
                                        'Number of Actives', title=total_actives_title, graph_type='bar')

                    plot_values_with_error(retrieved_dict_list[i], mean_bars[i], error_bars[i], per_iteration_outfile, index_iterations, 'Iterations', 
                                        'Number of Actives', title=per_iteration_actives_title, graph_type='bar')
            elif('price' in method_list[i]):
                if('max' in method_list[i]):
                    max_prices_title = 'Max Prices at each Iteration'
                    max_prices_outfile = output_directory + '/charts/max_prices_graph.png'
                    plot_values_with_error(retrieved_dict_list[i], mean_bars[i], error_bars[i], max_prices_outfile, index_iterations, 'Iterations', 
                                        'Number of Actives', title=max_prices_title, graph_type='line')
                    plot_prices_with_milestones(retrieved_dict_list[i], all_iteration_milestones, cost_milestones, index_iterations, 
                                                output_directory+'/charts/max_prices_graph', 'Iterations', 'Price', 'Max', figsize=(16,8))
                else:
                    mean_prices_title = 'Mean Prices at each Iteration'
                    mean_prices_outfile = output_directory + '/charts/mean_prices_graph.png'
                    plot_values_with_error(retrieved_dict_list[i], mean_bars[i], error_bars[i], mean_prices_outfile, index_iterations, 'Iterations', 
                                        'Number of Actives', title=mean_prices_title, graph_type='line')
                    plot_prices_with_milestones(retrieved_dict_list[i], all_iteration_milestones, cost_milestones, index_iterations, 
                                                output_directory+'/charts/mean_prices_graph', 'Iterations', 'Price', 'Mean', figsize=(16,8))


    
    ## Write summary stats to files
    os.makedirs(directory_path + 'summary/', exist_ok=True)

    #best_method_means = {key: round(value, 2) for key, value in best_method_means.items() if isinstance(value, (int, float)) and not pd.isna(value)}

    best_methods_df = pd.DataFrame.from_dict(best_methods, orient='index')
    best_methods_means_df = pd.DataFrame.from_dict(best_method_means, orient='index')
    best_methods_df.to_csv(directory_path + 'summary/most_actives_methods_raw.csv', index=True)
    best_methods_means_df.to_csv(directory_path + 'summary/mean_actives_methods_raw.csv', index=True)
    get_summary_dataframe(best_methods_df, threshold_pct=10).to_csv(directory_path + 'summary/most_actives_methods_summary.csv', index=False)
    get_summary_dataframe(best_methods_means_df, threshold_pct=10).to_csv(directory_path + 'summary/mean_actives_methods_summary.csv', index=False)

    ## Clusters
    active_clusters_df = pd.DataFrame.from_dict(all_cluster_actives, orient='index').fillna(0).sort_index(axis=1)
    active_clusters_percent_df = active_clusters_df.div(active_clusters_df.sum(axis=1), axis=0) * 100
    active_clusters_df.to_csv(directory_path + 'summary/all_active_clusters.csv', index=True)
    active_clusters_percent_df.to_csv(directory_path + 'summary/all_active_clusters_percent.csv', index=True)

    os.makedirs(directory_path + 'summary/clusters/', exist_ok=True)
    for N in [10,15,25,50]:

        top_percent_clusters_df = active_clusters_percent_df.apply(lambda row: row.nlargest(N), axis=1)
        df_melted = top_percent_clusters_df.reset_index().melt(id_vars='index', var_name='Column', value_name='Value')

        plt.figure(figsize=(14, 6))
        sns.barplot(data=df_melted, x='Column', y='Value', hue='index')
        plt.xlabel('Clusters')
        plt.ylabel('Percentage of Actives')
        plt.title('Top %s clusters selected by percent present'%(N))
        plt.legend(title='AID')
        plt.xticks(rotation=90)
        plt.tight_layout()
        #plt.show()
        plt.savefig(directory_path + 'summary/clusters/top_%s_clusters.png'%(N))
        plt.close()

    ## Plotting all the clusters
    plt.figure(figsize=(14, 6))
    sns.barplot(data=active_clusters_percent_df.reindex(columns=list(range(102))).reset_index().melt(id_vars='index', var_name='Column', value_name='Value'), 
                x='Column', y='Value', hue='index')
    plt.xlabel('Clusters')
    plt.ylabel('Percentage of Actives')
    plt.title('Percentage of Actives in all clusters')
    plt.legend(title='AID')
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(directory_path + 'summary/clusters/all_clusters.png')
    plt.close()