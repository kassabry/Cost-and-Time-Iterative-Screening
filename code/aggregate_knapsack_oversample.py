import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter, defaultdict
import math
from pipeline_utils import *
import sys
import argparse
from pandas.errors import DtypeWarning
import warnings

warnings.simplefilter(action='ignore', category=DtypeWarning)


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
                     baseline_list=['Random + Knapsack', 'Random + Knapsack (No Diversity)'],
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
            averages = [math.ceil(x) for x in temp_df.mean(axis=1) if ~np.isnan(x)]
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
                                          'Price', title=max_prices_title, graph_type='line')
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
                                          'Price', title=mean_prices_title, graph_type='line')
                    plot_prices_with_milestones(retrieved_dict_list[i], all_iteration_milestones, 
                                               cost_milestones, index_iterations, 
                                               charts_dir + f'mean_prices_graph{file_suffix}', 
                                               'Iterations', 'Price', 'Mean', figsize=(16, 8))

    return cum_sum_means


if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument('--directory', action='store', dest='directory', required=True,
                        help='Path to the root directory containing AID folders')
    parser.add_argument('--cluster_column', action='store', dest='cluster_column', required=False, default='Cluster')
    parser.add_argument('--target', action='store', dest='target', required=False, default='PUBCHEM_ACTIVITY_OUTCOME')

    given_args = parser.parse_args()
    
    directory_path = given_args.directory
    if not directory_path.endswith('/'):
        directory_path = directory_path + '/'
    
    target_name = given_args.target
    cluster_column = given_args.cluster_column

    # Baselines for this analysis (only knapsack methods)
    all_baselines = ['Random + Knapsack', 'Random + Knapsack (No Diversity)']
    cost_milestones = [5000, 10000, 25000, 50000, 75000]

    best_methods = {}
    best_method_means = {}
    all_cluster_actives = {}

    # Track best methods by oversample amount
    best_methods_by_oversample = defaultdict(dict)
    best_method_means_by_oversample = defaultdict(dict)

    # Discover all AIDs
    aid_dirs = [d for d in os.listdir(directory_path) 
                if os.path.isdir(os.path.join(directory_path, d)) and d.startswith('AID_')]
    
    print(f"Found {len(aid_dirs)} AID directories: {aid_dirs}\n")

    for AID in sorted(aid_dirs):
        print('##########################################')
        print(AID)
        print('##########################################\n')

        aid_path = os.path.join(directory_path, AID)
        
        cluster_actives = {}
        highest_retrieved_dict = create_empty_highest_retrieved_dict(all_baselines)

        # Main dictionaries (aggregate across all oversample amounts)
        rand_knapsack_dict = {}
        rand_knapsack_no_diversity_dict = {}

        # Dictionaries organized by oversample amount
        # Structure: {oversample_amount: {'rand_knapsack': {}, 'rand_knapsack_no_diversity': {}}}
        oversample_dicts = defaultdict(lambda: {
            'rand_knapsack': {},
            'rand_knapsack_no_diversity': {}
        })
        oversample_highest_retrieved = defaultdict(lambda: create_empty_highest_retrieved_dict(all_baselines))
        oversample_iteration_milestones = defaultdict(dict)
        oversample_cluster_actives = defaultdict(dict)

        all_iteration_milestones = {}
        
        # Track which oversample amounts we encounter
        encountered_oversamples = set()

        # Iterate through seed directories (AID_<number>_<seed>)
        seed_dirs = [d for d in os.listdir(aid_path) 
                     if os.path.isdir(os.path.join(aid_path, d)) and d.startswith(AID)]
        
        for seed_dir in sorted(seed_dirs):
            seed_path = os.path.join(aid_path, seed_dir)
            AID_seed = seed_dir  # e.g., AID_1454_1469935
            
            # Iterate through oversample amount directories
            oversample_dirs = [d for d in os.listdir(seed_path) 
                              if os.path.isdir(os.path.join(seed_path, d))]
            
            for oversample_amt in sorted(oversample_dirs, key=lambda x: int(x) if x.isdigit() else 0):
                oversample_path = os.path.join(seed_path, oversample_amt)
                
                # Check if this is a valid oversample directory (numeric)
                if not oversample_amt.isdigit():
                    continue
                
                encountered_oversamples.add(oversample_amt)
                
                # Look for the CSV files
                rand_knapsack_file = os.path.join(oversample_path, 'all_rand_knapsack.csv')
                rand_knapsack_no_div_file = os.path.join(oversample_path, 'all_rand_knapsack_no_diversity.csv')
                
                print(f"  {AID_seed} - oversample: {oversample_amt}")
                
                # Process Random + Knapsack
                if os.path.exists(rand_knapsack_file):
                    try:
                        temp_df = pd.read_csv(rand_knapsack_file, header=0)
                        
                        # Aggregate
                        rand_knapsack_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(
                            temp_df, rand_knapsack_dict, all_iteration_milestones, highest_retrieved_dict,
                            'Random + Knapsack', target_name, cost_milestones, cluster_actives, cluster_column, 
                            f"{AID_seed}_{oversample_amt}")
                        
                        # By oversample
                        oversample_dicts[oversample_amt]['rand_knapsack'], oversample_iteration_milestones[oversample_amt], \
                        oversample_cluster_actives[oversample_amt], oversample_highest_retrieved[oversample_amt] = accumulate_information(
                            temp_df, oversample_dicts[oversample_amt]['rand_knapsack'],
                            oversample_iteration_milestones[oversample_amt], oversample_highest_retrieved[oversample_amt],
                            'Random + Knapsack', target_name, cost_milestones,
                            oversample_cluster_actives[oversample_amt], cluster_column, AID_seed)
                        
                    except Exception as e:
                        print(f"    Error reading {rand_knapsack_file}: {e}")
                
                # Process Random + Knapsack (No Diversity)
                if os.path.exists(rand_knapsack_no_div_file):
                    try:
                        temp_df = pd.read_csv(rand_knapsack_no_div_file, header=0)
                        
                        # Aggregate
                        rand_knapsack_no_diversity_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(
                            temp_df, rand_knapsack_no_diversity_dict, all_iteration_milestones, highest_retrieved_dict,
                            'Random + Knapsack (No Diversity)', target_name, cost_milestones, cluster_actives, cluster_column,
                            f"{AID_seed}_{oversample_amt}")
                        
                        # By oversample
                        oversample_dicts[oversample_amt]['rand_knapsack_no_diversity'], oversample_iteration_milestones[oversample_amt], \
                        oversample_cluster_actives[oversample_amt], oversample_highest_retrieved[oversample_amt] = accumulate_information(
                            temp_df, oversample_dicts[oversample_amt]['rand_knapsack_no_diversity'],
                            oversample_iteration_milestones[oversample_amt], oversample_highest_retrieved[oversample_amt],
                            'Random + Knapsack (No Diversity)', target_name, cost_milestones,
                            oversample_cluster_actives[oversample_amt], cluster_column, AID_seed)
                        
                    except Exception as e:
                        print(f"    Error reading {rand_knapsack_no_div_file}: {e}")

        # Build dict_list for aggregate processing
        dict_list = [rand_knapsack_dict, rand_knapsack_no_diversity_dict]
        
        method_list = ['total', 'mean_price', 'max_price']
        output_directory = os.path.join(directory_path, AID)

        all_cluster_actives[AID] = cluster_actives
        best_methods[AID] = {key: (value if len(value) == 0 else max(value)) for key, value in highest_retrieved_dict.items()}

        # Process and plot aggregate data
        print(f"\n  Creating aggregate plots...")
        cum_sum_means = process_and_plot_data(
            dict_list, all_baselines, method_list, all_iteration_milestones,
            cost_milestones, output_directory, suffix='', file_suffix=''
        )
        
        if cum_sum_means and len(cum_sum_means) > 0 and cum_sum_means[0]:
            best_method_means[AID] = {key: (value if len(value) == 0 else max(value)) for key, value in cum_sum_means[0].items()}

        # Process and plot data for each oversample amount
        os.makedirs(os.path.join(output_directory, 'charts', 'by_oversample'), exist_ok=True)
        
        for oversample_amt in sorted(encountered_oversamples, key=lambda x: int(x) if x.isdigit() else 0):
            print(f"  Processing oversample amount: {oversample_amt}")
            
            # Build dict_list for this oversample amount
            os_dicts = oversample_dicts[oversample_amt]
            os_dict_list = [
                os_dicts['rand_knapsack'],
                os_dicts['rand_knapsack_no_diversity']
            ]
            
            # Check if there's actually data for this oversample amount
            has_data = any(len(d) > 0 for d in os_dict_list)
            if not has_data:
                print(f"    No data found for oversample {oversample_amt}, skipping...")
                continue
            
            os_output_dir = os.path.join(output_directory, 'charts', 'by_oversample', f'oversample_{oversample_amt}')
            os.makedirs(os_output_dir, exist_ok=True)
            
            os_cum_sum_means = process_and_plot_data(
                os_dict_list, all_baselines, method_list, 
                oversample_iteration_milestones[oversample_amt],
                cost_milestones, os_output_dir,
                suffix=f' (Oversample: {oversample_amt})',
                file_suffix=''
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
        
        print()

    ## Write summary stats to files
    summary_dir = os.path.join(directory_path, 'summary')
    os.makedirs(summary_dir, exist_ok=True)

    # Aggregate summaries
    if best_methods:
        best_methods_df = pd.DataFrame.from_dict(best_methods, orient='index')
        best_methods_df.to_csv(os.path.join(summary_dir, 'most_actives_methods_raw.csv'), index=True)
        get_summary_dataframe(best_methods_df, threshold_pct=10).to_csv(
            os.path.join(summary_dir, 'most_actives_methods_summary.csv'), index=False)
    
    if best_method_means:
        best_methods_means_df = pd.DataFrame.from_dict(best_method_means, orient='index')
        best_methods_means_df.to_csv(os.path.join(summary_dir, 'mean_actives_methods_raw.csv'), index=True)
        get_summary_dataframe(best_methods_means_df, threshold_pct=10).to_csv(
            os.path.join(summary_dir, 'mean_actives_methods_summary.csv'), index=False)

    # Summaries by oversample amount
    by_oversample_dir = os.path.join(summary_dir, 'by_oversample')
    os.makedirs(by_oversample_dir, exist_ok=True)
    
    for oversample_amt in sorted(best_methods_by_oversample.keys(), key=lambda x: int(x) if x.isdigit() else 0):
        os_dir = os.path.join(by_oversample_dir, f'oversample_{oversample_amt}')
        os.makedirs(os_dir, exist_ok=True)
        
        if best_methods_by_oversample[oversample_amt]:
            os_best_methods_df = pd.DataFrame.from_dict(best_methods_by_oversample[oversample_amt], orient='index')
            os_best_methods_df.to_csv(os.path.join(os_dir, 'most_actives_methods_raw.csv'), index=True)
            get_summary_dataframe(os_best_methods_df, threshold_pct=10).to_csv(
                os.path.join(os_dir, 'most_actives_methods_summary.csv'), index=False)
        
        if oversample_amt in best_method_means_by_oversample and best_method_means_by_oversample[oversample_amt]:
            os_means_df = pd.DataFrame.from_dict(best_method_means_by_oversample[oversample_amt], orient='index')
            os_means_df.to_csv(os.path.join(os_dir, 'mean_actives_methods_raw.csv'), index=True)
            get_summary_dataframe(os_means_df, threshold_pct=10).to_csv(
                os.path.join(os_dir, 'mean_actives_methods_summary.csv'), index=False)

    # Create comparison plot across oversample amounts
    if len(best_method_means_by_oversample) > 1:
        print("\nCreating oversample comparison plots...")
        comparison_dir = os.path.join(summary_dir, 'oversample_comparison')
        os.makedirs(comparison_dir, exist_ok=True)
        
        # For each AID, create comparison across oversample amounts
        all_aids_in_oversample = set()
        for os_data in best_method_means_by_oversample.values():
            all_aids_in_oversample.update(os_data.keys())
        
        # =====================================================
        # Per-AID comparison plots (Mean Actives)
        # =====================================================
        for aid in sorted(all_aids_in_oversample):
            comparison_data = {}
            for oversample_amt in sorted(best_method_means_by_oversample.keys(), key=lambda x: int(x) if x.isdigit() else 0):
                os_data = best_method_means_by_oversample[oversample_amt]
                if aid in os_data:
                    comparison_data[f'Oversample_{oversample_amt}'] = os_data[aid]
            
            if len(comparison_data) > 1:
                comparison_df = pd.DataFrame.from_dict(comparison_data, orient='index')
                
                # Create bar plot comparing oversample amounts (Mean Actives)
                fig, ax = plt.subplots(figsize=(12, 6))
                comparison_df.T.plot(kind='bar', ax=ax)
                ax.set_xlabel('Baseline Method')
                ax.set_ylabel('Mean Actives Retrieved')
                ax.set_title(f'{aid}: Mean Actives Comparison Across Oversample Amounts')
                ax.legend(title='Oversample Amount', bbox_to_anchor=(1.05, 1), loc='upper left')
                plt.xticks(rotation=45, ha='right')
                plt.tight_layout()
                plt.savefig(os.path.join(comparison_dir, f'{aid}_mean_comparison.png'), dpi=150, bbox_inches='tight')
                plt.close()
        
        # =====================================================
        # Per-AID comparison plots (Max Actives)
        # =====================================================
        for aid in sorted(all_aids_in_oversample):
            comparison_data = {}
            for oversample_amt in sorted(best_methods_by_oversample.keys(), key=lambda x: int(x) if x.isdigit() else 0):
                os_data = best_methods_by_oversample[oversample_amt]
                if aid in os_data:
                    comparison_data[f'Oversample_{oversample_amt}'] = os_data[aid]
            
            if len(comparison_data) > 1:
                comparison_df = pd.DataFrame.from_dict(comparison_data, orient='index')
                
                # Create bar plot comparing oversample amounts (Max Actives)
                fig, ax = plt.subplots(figsize=(12, 6))
                comparison_df.T.plot(kind='bar', ax=ax)
                ax.set_xlabel('Baseline Method')
                ax.set_ylabel('Max Actives Retrieved')
                ax.set_title(f'{aid}: Max Actives Comparison Across Oversample Amounts')
                ax.legend(title='Oversample Amount', bbox_to_anchor=(1.05, 1), loc='upper left')
                plt.xticks(rotation=45, ha='right')
                plt.tight_layout()
                plt.savefig(os.path.join(comparison_dir, f'{aid}_max_comparison.png'), dpi=150, bbox_inches='tight')
                plt.close()
        
        # =====================================================
        # Overall heatmaps (Mean and Max)
        # =====================================================
        print("Creating overall comparison plots...")
        
        # Build data for heatmaps - separate columns for each method
        # Structure: AID -> {oversample_method: value}
        mean_heatmap_knapsack = {}
        mean_heatmap_no_diversity = {}
        max_heatmap_knapsack = {}
        max_heatmap_no_diversity = {}
        
        for oversample_amt in sorted(best_method_means_by_oversample.keys(), key=lambda x: int(x) if x.isdigit() else 0):
            os_mean_data = best_method_means_by_oversample.get(oversample_amt, {})
            os_max_data = best_methods_by_oversample.get(oversample_amt, {})
            
            for aid in all_aids_in_oversample:
                if aid not in mean_heatmap_knapsack:
                    mean_heatmap_knapsack[aid] = {}
                    mean_heatmap_no_diversity[aid] = {}
                    max_heatmap_knapsack[aid] = {}
                    max_heatmap_no_diversity[aid] = {}
                
                # Mean values
                if aid in os_mean_data:
                    values = os_mean_data[aid]
                    mean_heatmap_knapsack[aid][int(oversample_amt)] = values.get('Random + Knapsack', np.nan)
                    mean_heatmap_no_diversity[aid][int(oversample_amt)] = values.get('Random + Knapsack (No Diversity)', np.nan)
                
                # Max values
                if aid in os_max_data:
                    values = os_max_data[aid]
                    max_heatmap_knapsack[aid][int(oversample_amt)] = values.get('Random + Knapsack', np.nan)
                    max_heatmap_no_diversity[aid][int(oversample_amt)] = values.get('Random + Knapsack (No Diversity)', np.nan)
        
        # Create Mean Actives heatmaps
        if mean_heatmap_knapsack:
            # Random + Knapsack Mean
            df_knapsack = pd.DataFrame.from_dict(mean_heatmap_knapsack, orient='index')
            df_knapsack = df_knapsack.reindex(sorted(df_knapsack.columns), axis=1)
            
            fig, ax = plt.subplots(figsize=(12, max(6, len(df_knapsack) * 0.5)))
            sns.heatmap(df_knapsack, annot=True, fmt='.0f', cmap='YlOrRd', ax=ax)
            ax.set_xlabel('Oversample Amount')
            ax.set_ylabel('AID')
            ax.set_title('Mean Actives Retrieved - Random + Knapsack')
            plt.tight_layout()
            plt.savefig(os.path.join(comparison_dir, 'mean_heatmap_knapsack.png'), dpi=150, bbox_inches='tight')
            plt.close()
            
            # Random + Knapsack (No Diversity) Mean
            df_no_div = pd.DataFrame.from_dict(mean_heatmap_no_diversity, orient='index')
            df_no_div = df_no_div.reindex(sorted(df_no_div.columns), axis=1)
            
            fig, ax = plt.subplots(figsize=(12, max(6, len(df_no_div) * 0.5)))
            sns.heatmap(df_no_div, annot=True, fmt='.0f', cmap='YlOrRd', ax=ax)
            ax.set_xlabel('Oversample Amount')
            ax.set_ylabel('AID')
            ax.set_title('Mean Actives Retrieved - Random + Knapsack (No Diversity)')
            plt.tight_layout()
            plt.savefig(os.path.join(comparison_dir, 'mean_heatmap_no_diversity.png'), dpi=150, bbox_inches='tight')
            plt.close()
            
            # Difference heatmap (Knapsack - No Diversity) for Mean
            df_diff = df_knapsack - df_no_div
            fig, ax = plt.subplots(figsize=(12, max(6, len(df_diff) * 0.5)))
            sns.heatmap(df_diff, annot=True, fmt='.0f', cmap='RdYlGn', center=0, ax=ax)
            ax.set_xlabel('Oversample Amount')
            ax.set_ylabel('AID')
            ax.set_title('Mean Actives Difference (Knapsack - No Diversity)\nGreen = Knapsack better, Red = No Diversity better')
            plt.tight_layout()
            plt.savefig(os.path.join(comparison_dir, 'mean_heatmap_difference.png'), dpi=150, bbox_inches='tight')
            plt.close()
        
        # Create Max Actives heatmaps
        if max_heatmap_knapsack:
            # Random + Knapsack Max
            df_knapsack_max = pd.DataFrame.from_dict(max_heatmap_knapsack, orient='index')
            df_knapsack_max = df_knapsack_max.reindex(sorted(df_knapsack_max.columns), axis=1)
            
            fig, ax = plt.subplots(figsize=(12, max(6, len(df_knapsack_max) * 0.5)))
            sns.heatmap(df_knapsack_max, annot=True, fmt='.0f', cmap='YlOrRd', ax=ax)
            ax.set_xlabel('Oversample Amount')
            ax.set_ylabel('AID')
            ax.set_title('Max Actives Retrieved - Random + Knapsack')
            plt.tight_layout()
            plt.savefig(os.path.join(comparison_dir, 'max_heatmap_knapsack.png'), dpi=150, bbox_inches='tight')
            plt.close()
            
            # Random + Knapsack (No Diversity) Max
            df_no_div_max = pd.DataFrame.from_dict(max_heatmap_no_diversity, orient='index')
            df_no_div_max = df_no_div_max.reindex(sorted(df_no_div_max.columns), axis=1)
            
            fig, ax = plt.subplots(figsize=(12, max(6, len(df_no_div_max) * 0.5)))
            sns.heatmap(df_no_div_max, annot=True, fmt='.0f', cmap='YlOrRd', ax=ax)
            ax.set_xlabel('Oversample Amount')
            ax.set_ylabel('AID')
            ax.set_title('Max Actives Retrieved - Random + Knapsack (No Diversity)')
            plt.tight_layout()
            plt.savefig(os.path.join(comparison_dir, 'max_heatmap_no_diversity.png'), dpi=150, bbox_inches='tight')
            plt.close()
            
            # Difference heatmap (Knapsack - No Diversity) for Max
            df_diff_max = df_knapsack_max - df_no_div_max
            fig, ax = plt.subplots(figsize=(12, max(6, len(df_diff_max) * 0.5)))
            sns.heatmap(df_diff_max, annot=True, fmt='.0f', cmap='RdYlGn', center=0, ax=ax)
            ax.set_xlabel('Oversample Amount')
            ax.set_ylabel('AID')
            ax.set_title('Max Actives Difference (Knapsack - No Diversity)\nGreen = Knapsack better, Red = No Diversity better')
            plt.tight_layout()
            plt.savefig(os.path.join(comparison_dir, 'max_heatmap_difference.png'), dpi=150, bbox_inches='tight')
            plt.close()
        
        # =====================================================
        # Comprehensive comparison CSV with both methods
        # =====================================================
        print("Creating comprehensive comparison CSV...")
        
        comparison_rows = []
        for aid in sorted(all_aids_in_oversample):
            for oversample_amt in sorted(best_method_means_by_oversample.keys(), key=lambda x: int(x) if x.isdigit() else 0):
                row = {
                    'AID': aid,
                    'Oversample': int(oversample_amt)
                }
                
                # Mean values
                if aid in best_method_means_by_oversample.get(oversample_amt, {}):
                    mean_vals = best_method_means_by_oversample[oversample_amt][aid]
                    row['Mean_Knapsack'] = mean_vals.get('Random + Knapsack', np.nan)
                    row['Mean_No_Diversity'] = mean_vals.get('Random + Knapsack (No Diversity)', np.nan)
                    
                    # Calculate difference and percentage
                    if pd.notna(row['Mean_Knapsack']) and pd.notna(row['Mean_No_Diversity']):
                        row['Mean_Difference'] = row['Mean_Knapsack'] - row['Mean_No_Diversity']
                        if row['Mean_No_Diversity'] != 0:
                            row['Mean_Pct_Diff'] = ((row['Mean_Knapsack'] - row['Mean_No_Diversity']) / row['Mean_No_Diversity']) * 100
                        else:
                            row['Mean_Pct_Diff'] = np.nan
                        row['Mean_Winner'] = 'Knapsack' if row['Mean_Difference'] > 0 else ('No Diversity' if row['Mean_Difference'] < 0 else 'Tie')
                    else:
                        row['Mean_Difference'] = np.nan
                        row['Mean_Pct_Diff'] = np.nan
                        row['Mean_Winner'] = np.nan
                else:
                    row['Mean_Knapsack'] = np.nan
                    row['Mean_No_Diversity'] = np.nan
                    row['Mean_Difference'] = np.nan
                    row['Mean_Pct_Diff'] = np.nan
                    row['Mean_Winner'] = np.nan
                
                # Max values
                if aid in best_methods_by_oversample.get(oversample_amt, {}):
                    max_vals = best_methods_by_oversample[oversample_amt][aid]
                    row['Max_Knapsack'] = max_vals.get('Random + Knapsack', np.nan)
                    row['Max_No_Diversity'] = max_vals.get('Random + Knapsack (No Diversity)', np.nan)
                    
                    # Calculate difference and percentage
                    if pd.notna(row['Max_Knapsack']) and pd.notna(row['Max_No_Diversity']):
                        row['Max_Difference'] = row['Max_Knapsack'] - row['Max_No_Diversity']
                        if row['Max_No_Diversity'] != 0:
                            row['Max_Pct_Diff'] = ((row['Max_Knapsack'] - row['Max_No_Diversity']) / row['Max_No_Diversity']) * 100
                        else:
                            row['Max_Pct_Diff'] = np.nan
                        row['Max_Winner'] = 'Knapsack' if row['Max_Difference'] > 0 else ('No Diversity' if row['Max_Difference'] < 0 else 'Tie')
                    else:
                        row['Max_Difference'] = np.nan
                        row['Max_Pct_Diff'] = np.nan
                        row['Max_Winner'] = np.nan
                else:
                    row['Max_Knapsack'] = np.nan
                    row['Max_No_Diversity'] = np.nan
                    row['Max_Difference'] = np.nan
                    row['Max_Pct_Diff'] = np.nan
                    row['Max_Winner'] = np.nan
                
                comparison_rows.append(row)
        
        comparison_df = pd.DataFrame(comparison_rows)
        comparison_df.to_csv(os.path.join(comparison_dir, 'method_comparison_detailed.csv'), index=False)
        
        # Create a summary pivot table
        if not comparison_df.empty:
            # Pivot for Mean Knapsack
            pivot_mean_knapsack = comparison_df.pivot(index='AID', columns='Oversample', values='Mean_Knapsack')
            pivot_mean_knapsack.to_csv(os.path.join(comparison_dir, 'pivot_mean_knapsack.csv'))
            
            # Pivot for Mean No Diversity
            pivot_mean_no_div = comparison_df.pivot(index='AID', columns='Oversample', values='Mean_No_Diversity')
            pivot_mean_no_div.to_csv(os.path.join(comparison_dir, 'pivot_mean_no_diversity.csv'))
            
            # Pivot for Max Knapsack
            pivot_max_knapsack = comparison_df.pivot(index='AID', columns='Oversample', values='Max_Knapsack')
            pivot_max_knapsack.to_csv(os.path.join(comparison_dir, 'pivot_max_knapsack.csv'))
            
            # Pivot for Max No Diversity
            pivot_max_no_div = comparison_df.pivot(index='AID', columns='Oversample', values='Max_No_Diversity')
            pivot_max_no_div.to_csv(os.path.join(comparison_dir, 'pivot_max_no_diversity.csv'))
            
            # Create summary statistics
            summary_stats = []
            for oversample_amt in sorted(comparison_df['Oversample'].unique()):
                subset = comparison_df[comparison_df['Oversample'] == oversample_amt]
                stats = {
                    'Oversample': oversample_amt,
                    'Mean_Knapsack_Wins': (subset['Mean_Winner'] == 'Knapsack').sum(),
                    'Mean_No_Diversity_Wins': (subset['Mean_Winner'] == 'No Diversity').sum(),
                    'Mean_Ties': (subset['Mean_Winner'] == 'Tie').sum(),
                    'Mean_Avg_Diff': subset['Mean_Difference'].mean(),
                    'Mean_Avg_Pct_Diff': subset['Mean_Pct_Diff'].mean(),
                    'Max_Knapsack_Wins': (subset['Max_Winner'] == 'Knapsack').sum(),
                    'Max_No_Diversity_Wins': (subset['Max_Winner'] == 'No Diversity').sum(),
                    'Max_Ties': (subset['Max_Winner'] == 'Tie').sum(),
                    'Max_Avg_Diff': subset['Max_Difference'].mean(),
                    'Max_Avg_Pct_Diff': subset['Max_Pct_Diff'].mean(),
                }
                summary_stats.append(stats)
            
            summary_df = pd.DataFrame(summary_stats)
            summary_df.to_csv(os.path.join(comparison_dir, 'method_comparison_summary.csv'), index=False)
            
            print(f"\n  Method Comparison Summary:")
            print(summary_df.to_string(index=False))

    ## Clusters
    if all_cluster_actives:
        clusters_dir = os.path.join(summary_dir, 'clusters')
        os.makedirs(clusters_dir, exist_ok=True)
        
        active_clusters_df = pd.DataFrame.from_dict(all_cluster_actives, orient='index').fillna(0).sort_index(axis=1)
        active_clusters_percent_df = active_clusters_df.div(active_clusters_df.sum(axis=1), axis=0) * 100
        active_clusters_df.to_csv(os.path.join(summary_dir, 'all_active_clusters.csv'), index=True)
        active_clusters_percent_df.to_csv(os.path.join(summary_dir, 'all_active_clusters_percent.csv'), index=True)

        for N in [10, 15, 25, 50]:
            if len(active_clusters_percent_df.columns) >= N:
                top_percent_clusters_df = active_clusters_percent_df.apply(lambda row: row.nlargest(N), axis=1)
                df_melted = top_percent_clusters_df.reset_index().melt(id_vars='index', var_name='Column', value_name='Value')

                plt.figure(figsize=(14, 6))
                sns.barplot(data=df_melted, x='Column', y='Value', hue='index')
                plt.xlabel('Clusters')
                plt.ylabel('Percentage of Actives')
                plt.title(f'Top {N} clusters selected by percent present')
                plt.legend(title='AID', bbox_to_anchor=(1.05, 1), loc='upper left')
                plt.xticks(rotation=90)
                plt.tight_layout()
                plt.savefig(os.path.join(clusters_dir, f'top_{N}_clusters.png'), dpi=150, bbox_inches='tight')
                plt.close()

    print("\nDone! Summary files and plots created.")
    print(f"\nOutput locations:")
    print(f"  - Summary files: {summary_dir}")
    print(f"  - Per-AID charts: {directory_path}<AID>/charts/")
    print(f"  - By-oversample charts: {directory_path}<AID>/charts/by_oversample/")
