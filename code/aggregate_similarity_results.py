import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import math
import sys
import argparse
from pandas.errors import DtypeWarning
import warnings

warnings.simplefilter(action='ignore', category=DtypeWarning)

# Fingerprint columns
FINGERPRINT_COLS = [f'pos_{i}' for i in range(1, 1025)]


def tanimoto_dissimilarity(X, Y, X_batch_size=50, Y_batch_size=50):
    """
    Computes tanimoto dissimilarity between two vectors. 
    """
    n_features = X.shape[-1]
    if X.ndim == 1:
        X = X.reshape(-1, n_features)
    if Y.ndim == 1:
        Y = Y.reshape(-1, n_features)    
    tan_sim = []
    X_total_batches = X.shape[0] // X_batch_size + 1
    Y_total_batches = Y.shape[0] // Y_batch_size + 1
    for X_batch_i in range(X_total_batches):
        X_start_idx = X_batch_i * X_batch_size
        X_end_idx = min((X_batch_i + 1) * X_batch_size, X.shape[0])
        X_batch = X[X_start_idx:X_end_idx, :].astype(np.float32)
        for Y_batch_i in range(Y_total_batches):
            Y_start_idx = Y_batch_i * Y_batch_size
            Y_end_idx = min((Y_batch_i + 1) * Y_batch_size, Y.shape[0])
            Y_batch = Y[Y_start_idx:Y_end_idx, :].astype(np.float32)
            
            # adapted from: https://github.com/deepchem/deepchem
            numerator = np.dot(X_batch, Y_batch.T).flatten()
            denominator = n_features - np.dot(1 - X_batch, (1 - Y_batch).T).flatten()
            
            tan_sim.append(numerator / denominator)
    tan_sim = np.hstack(tan_sim)
    return 1.0 - tan_sim


def tanimoto_similarity(X, Y, X_batch_size=50, Y_batch_size=50):
    """
    Computes tanimoto similarity (1 - dissimilarity) between two vectors.
    """
    return 1.0 - tanimoto_dissimilarity(X, Y, X_batch_size, Y_batch_size)


def calculate_average_pairwise_similarity(fingerprints):
    """
    Calculate the average pairwise Tanimoto similarity for a set of fingerprints.
    
    Parameters:
    -----------
    fingerprints : np.ndarray
        Array of shape (n_samples, n_features) containing fingerprint vectors
    
    Returns:
    --------
    float : Average pairwise Tanimoto similarity (excluding self-comparisons)
    """
    if fingerprints.shape[0] < 2:
        return np.nan  # Need at least 2 molecules to compute pairwise similarity
    
    # Compute all pairwise similarities
    similarities = tanimoto_similarity(fingerprints, fingerprints)
    
    # Reshape to matrix form
    n = fingerprints.shape[0]
    sim_matrix = similarities.reshape(n, n)
    
    # Get upper triangle indices (excluding diagonal - self-comparisons)
    upper_tri_indices = np.triu_indices(n, k=1)
    pairwise_sims = sim_matrix[upper_tri_indices]
    
    return np.mean(pairwise_sims)


def get_iteration_similarities(dataframe, target_name, max_iterations):
    """
    Calculate average Tanimoto similarity of active molecules at each iteration.
    
    Parameters:
    -----------
    dataframe : pd.DataFrame
        DataFrame containing molecule data with fingerprints and iteration info
    target_name : str
        Column name for activity outcome (1 = active)
    max_iterations : int
        Maximum number of iterations
    
    Returns:
    --------
    tuple : (similarities list, counts list)
    """
    iteration_similarities = []
    iteration_counts = []
    
    for i in range(int(max_iterations)):
        iter_df = dataframe[dataframe['Iteration'] == i]
        active_df = iter_df[iter_df[target_name] == 1]
        
        n_actives = len(active_df)
        iteration_counts.append(n_actives)
        
        if n_actives < 2:
            iteration_similarities.append(np.nan)
            continue
        
        # Check if fingerprint columns exist
        available_cols = [col for col in FINGERPRINT_COLS if col in active_df.columns]
        if len(available_cols) == 0:
            iteration_similarities.append(np.nan)
            continue
        
        fingerprints = active_df[available_cols].values
        avg_sim = calculate_average_pairwise_similarity(fingerprints)
        iteration_similarities.append(avg_sim)
    
    return iteration_similarities, iteration_counts


def get_cumulative_similarities(dataframe, target_name, max_iterations):
    """
    Calculate cumulative average Tanimoto similarity of active molecules up to each iteration.
    
    Parameters:
    -----------
    dataframe : pd.DataFrame
        DataFrame containing molecule data with fingerprints and iteration info
    target_name : str
        Column name for activity outcome (1 = active)
    max_iterations : int
        Maximum number of iterations
    
    Returns:
    --------
    tuple : (cumulative similarities list, cumulative counts list)
    """
    cumulative_similarities = []
    cumulative_counts = []
    
    for i in range(int(max_iterations)):
        cumulative_df = dataframe[dataframe['Iteration'] <= i]
        active_df = cumulative_df[cumulative_df[target_name] == 1]
        
        n_actives = len(active_df)
        cumulative_counts.append(n_actives)
        
        if n_actives < 2:
            cumulative_similarities.append(np.nan)
            continue
        
        available_cols = [col for col in FINGERPRINT_COLS if col in active_df.columns]
        if len(available_cols) == 0:
            cumulative_similarities.append(np.nan)
            continue
        
        fingerprints = active_df[available_cols].values
        avg_sim = calculate_average_pairwise_similarity(fingerprints)
        cumulative_similarities.append(avg_sim)
    
    return cumulative_similarities, cumulative_counts


def get_similarity_information(dataframe, target_name):
    """
    Calculate all similarity information for a given dataframe.
    
    Returns:
    --------
    tuple : (per_iteration_similarities, per_iteration_counts, 
             cumulative_similarities, cumulative_counts)
    """
    max_iterations = int(max(dataframe['Iteration']) + 1)
    
    per_iteration_sims, per_iteration_counts = get_iteration_similarities(
        dataframe, target_name, max_iterations
    )
    cumulative_sims, cumulative_counts = get_cumulative_similarities(
        dataframe, target_name, max_iterations
    )
    
    return per_iteration_sims, per_iteration_counts, cumulative_sims, cumulative_counts


def accumulate_similarity_information(dataframe, baseline_dict, baseline_name, target_name, AID_seed):
    """
    Accumulate similarity information into the respective dictionaries.
    """
    per_iter_sims, per_iter_counts, cumulative_sims, cumulative_counts = get_similarity_information(
        dataframe, target_name
    )
    
    baseline_dict[AID_seed + '_per_iteration_sim'] = per_iter_sims
    baseline_dict[AID_seed + '_per_iteration_count'] = per_iter_counts
    baseline_dict[AID_seed + '_cumulative_sim'] = cumulative_sims
    baseline_dict[AID_seed + '_cumulative_count'] = cumulative_counts
    
    return baseline_dict


def calculate_mean_and_error(data_dict):
    """
    Calculate mean and error across different seeds for each experiment.
    
    data_dict: {experiment: {seed: [values]}}
    Returns: means and errors for each experiment
    """
    means = {}
    errors = {}
    
    for experiment, seeds_dict in data_dict.items():
        all_values = list(seeds_dict.values())
        
        if not all_values:
            continue
        
        # Find max length and pad with NaN
        max_len = max(len(v) for v in all_values) if all_values else 0
        if max_len == 0:
            continue
            
        padded_values = []
        for values in all_values:
            padded = list(values) + [np.nan] * (max_len - len(values))
            padded_values.append(padded)
        
        values_array = np.array(padded_values)
        
        # Calculate mean and standard error across seeds (suppress expected warnings)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            means[experiment] = np.nanmean(values_array, axis=0)
            errors[experiment] = np.nanstd(values_array, axis=0) / np.sqrt(np.sum(~np.isnan(values_array), axis=0))
    
    return means, errors


def get_similarity_dictionaries(value_dict, 
                                baseline_list=['Bandit', 'Bandit Unaware', 'Greedy Activity', 'Greedy Cost', 
                                               'BO + Knapsack', 'Random + Knapsack', 'BO + Knapsack (No Diversity)', 
                                               'Random + Knapsack (No Diversity)', 'BO + Random', 'Random + Random'],
                                method_list=['per_iteration_sim', 'cumulative_sim', 
                                             'per_iteration_count', 'cumulative_count']):
    """
    Return the dictionaries for each method listed.
    """
    total_dicts = [{} for _ in method_list]
    plot_mean_dicts = [{} for _ in method_list]
    error_bar_means_dicts = [{} for _ in method_list]
    error_bar_errors_dicts = [{} for _ in method_list]
    
    for i in range(len(baseline_list)):
        for j in range(len(method_list)):
            total_dicts[j][baseline_list[i]] = {
                key: count for key, count in value_dict[i].items() if method_list[j] in key
            }
    
    for i in range(len(method_list)):
        means, errors = calculate_mean_and_error(total_dicts[i])
        error_bar_means_dicts[i] = means
        error_bar_errors_dicts[i] = errors
    
    for i in range(len(method_list)):
        for j in range(len(baseline_list)):
            temp_df = pd.DataFrame({k: pd.Series(v) for k, v in total_dicts[i][baseline_list[j]].items()})
            averages = list(temp_df.mean(axis=1).dropna())
            plot_mean_dicts[i][baseline_list[j]] = averages
    
    return plot_mean_dicts, error_bar_means_dicts, error_bar_errors_dicts


def plot_similarity_with_error(plot_dict, mean_dict, error_dict, outfile, index_iterations, 
                               xlabel, ylabel, title='', figsize=(12, 8),
                               count_mean_dict=None, count_error_dict=None):
    """
    Plot similarity values with error bars, optionally with counts on secondary axis.
    """
    fig, ax1 = plt.subplots(figsize=figsize)
    
    # Filter to only baselines with data
    valid_baselines = [b for b in mean_dict.keys() if len(mean_dict[b]) > 0]
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(valid_baselines), 1)))
    
    for idx, baseline in enumerate(valid_baselines):
        means = mean_dict[baseline]
        if len(means) == 0:
            continue
        
        # Convert to numpy array if needed
        means = np.array(means)
        errors = np.array(error_dict.get(baseline, np.zeros_like(means)))
        x_vals = range(len(means))
        
        ax1.plot(x_vals, means, label=baseline, color=colors[idx], linewidth=2)
        ax1.fill_between(x_vals, means - errors, means + errors, alpha=0.2, color=colors[idx])
    
    ax1.set_xlabel(xlabel, fontsize=12)
    ax1.set_ylabel(ylabel, fontsize=12)
    ax1.set_title(title, fontsize=14)
    if valid_baselines:
        ax1.legend(loc='upper left', fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # Add counts on secondary axis if provided
    if count_mean_dict is not None:
        ax2 = ax1.twinx()
        for idx, baseline in enumerate(valid_baselines):
            counts = count_mean_dict.get(baseline, [])
            if len(counts) == 0:
                continue
            counts = np.array(counts)
            x_vals = range(len(counts))
            ax2.plot(x_vals, counts, linestyle='--', color=colors[idx], linewidth=1, alpha=0.5)
        
        ax2.set_ylabel('Number of Actives', fontsize=12, color='gray')
        ax2.tick_params(axis='y', labelcolor='gray')
    
    plt.tight_layout()
    plt.savefig(outfile, dpi=150, bbox_inches='tight')
    plt.close()


def save_similarity_csv(mean_sim_dict, error_sim_dict, mean_count_dict, error_count_dict, 
                        outfile, metric_name='similarity'):
    """
    Save similarity and count data to CSV file.
    """
    rows = []
    
    # Get all baselines
    all_baselines = set(mean_sim_dict.keys()) | set(mean_count_dict.keys())
    
    for baseline in all_baselines:
        sims = mean_sim_dict.get(baseline, [])
        sim_errors = error_sim_dict.get(baseline, [])
        counts = mean_count_dict.get(baseline, [])
        count_errors = error_count_dict.get(baseline, [])
        
        # Convert to lists if numpy arrays and check length properly
        sims = list(sims) if hasattr(sims, '__len__') else []
        sim_errors = list(sim_errors) if hasattr(sim_errors, '__len__') else []
        counts = list(counts) if hasattr(counts, '__len__') else []
        count_errors = list(count_errors) if hasattr(count_errors, '__len__') else []
        
        max_len = max(len(sims), len(counts)) if len(sims) > 0 or len(counts) > 0 else 0
        
        for i in range(max_len):
            row = {
                'baseline': baseline,
                'iteration': i,
                f'{metric_name}': sims[i] if i < len(sims) else np.nan,
                f'{metric_name}_stderr': sim_errors[i] if i < len(sim_errors) else np.nan,
                'active_count': counts[i] if i < len(counts) else np.nan,
                'active_count_stderr': count_errors[i] if i < len(count_errors) else np.nan,
            }
            rows.append(row)
    
    df = pd.DataFrame(rows)
    df.to_csv(outfile, index=False)
    return df


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Aggregate Tanimoto similarity results from active learning runs')
    parser.add_argument('--directory', action='store', dest='directory', required=True,
                        help='Path to directory containing results')
    parser.add_argument('--target', action='store', dest='target', required=False, 
                        default='PUBCHEM_ACTIVITY_OUTCOME',
                        help='Column name for activity outcome')

    given_args = parser.parse_args()
    
    directory_path = given_args.directory
    target_name = given_args.target

    # Getting jobs that finished a large number of runs
    high_threshold = 4
    all_combos = []
    for file in os.listdir(directory_path):
        if os.path.isdir(directory_path + file):
            for fname in os.listdir(directory_path + file):
                combo = '_'.join(fname.split('_')[0:2])
                all_combos.append(combo)

    counter_combos = {key: count for key, count in Counter(all_combos).items() if count > high_threshold}
    valuable_aids = list(counter_combos.keys())

    all_baselines = ['Bandit', 'Bandit Unaware', 'BO + Knapsack', 'Random + Knapsack', 
                     'BO + Knapsack (No Diversity)', 'Random + Knapsack (No Diversity)',
                     'BO + Random', 'Double Random', 'Greedy Cost', 'Greedy Activity']
    
    best_final_similarities = {}
    best_final_counts = {}
    best_similarity_means = {}

    for AID in valuable_aids:
        print('##########################################')
        print(AID)
        print('##########################################\n')

        # Initialize dictionaries for each baseline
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

        for directory in os.listdir(directory_path):
            if os.path.isdir(directory_path + directory) and AID in directory:
                new_dir = directory_path + '/' + directory + '/'
                AID_seed = '_'.join(directory.split('_')[:3])
                if os.path.isdir(new_dir):
                    for upper_dir in os.listdir(new_dir):
                        # Skip non-data directories
                        if upper_dir in ['charts', 'summary', '__pycache__']:
                            continue
                        new_dir_path = new_dir + '/' + upper_dir + '/'
                        AID_seed = '_'.join(upper_dir.split('_')[:4])
                        print(f"Processing: {AID_seed}")
                        
                        if os.path.isdir(new_dir_path):
                            for fname in os.listdir(new_dir_path):
                                
                                if 'bandit' in fname:
                                    try:
                                        if 'unaware' in fname:
                                            temp_bandit = pd.read_csv(
                                                new_dir_path + fname + '/bandit_unaware/bo_bandit_selected_points.csv', 
                                                header=0
                                            )
                                            bandit_unaware_dict = accumulate_similarity_information(
                                                temp_bandit, bandit_unaware_dict, 'Bandit Unaware', 
                                                target_name, AID_seed
                                            )
                                        else:
                                            temp_bandit = pd.read_csv(
                                                new_dir_path + fname + '/bandit/all_bandit.csv', 
                                                header=0
                                            )
                                            bandit_dict = accumulate_similarity_information(
                                                temp_bandit, bandit_dict, 'Bandit', 
                                                target_name, AID_seed
                                            )
                                    except:
                                        if 'unaware' in fname:
                                            temp_bandit = pd.read_csv(
                                                new_dir_path + fname + '/all_bandit.csv', 
                                                header=0
                                            )
                                            bandit_unaware_dict = accumulate_similarity_information(
                                                temp_bandit, bandit_unaware_dict, 'Bandit Unaware', 
                                                target_name, AID_seed
                                            )
                                        else:
                                            temp_bandit = pd.read_csv(
                                                new_dir_path + fname + '/all_bandit.csv', 
                                                header=0
                                            )
                                            bandit_dict = accumulate_similarity_information(
                                                temp_bandit, bandit_dict, 'Bandit', 
                                                target_name, AID_seed
                                            )

                                elif 'knapsack' in fname:
                                    try:
                                        temp_bo_knap = pd.read_csv(
                                            new_dir_path + fname + '/knapsack/all_bo_knapsack.csv', 
                                            header=0
                                        )
                                        temp_bo_knap_diversity = pd.read_csv(
                                            new_dir_path + fname + '/knapsack/all_bo_knapsack_no_diversity.csv', 
                                            header=0
                                        )
                                        temp_rand_knap = pd.read_csv(
                                            new_dir_path + fname + '/knapsack/all_rand_knapsack.csv', 
                                            header=0
                                        )
                                        temp_rand_knap_diversity = pd.read_csv(
                                            new_dir_path + fname + '/knapsack/all_rand_knapsack_no_diversity.csv', 
                                            header=0
                                        )

                                        bo_knapsack_dict = accumulate_similarity_information(
                                            temp_bo_knap, bo_knapsack_dict, 'BO + Knapsack', 
                                            target_name, AID_seed
                                        )
                                        bo_knapsack_dict_diversity = accumulate_similarity_information(
                                            temp_bo_knap_diversity, bo_knapsack_dict_diversity, 
                                            'BO + Knapsack (No Diversity)', target_name, AID_seed
                                        )
                                        rand_knapsack_dict = accumulate_similarity_information(
                                            temp_rand_knap, rand_knapsack_dict, 'Random + Knapsack', 
                                            target_name, AID_seed
                                        )
                                        rand_knapsack_dict_diversity = accumulate_similarity_information(
                                            temp_rand_knap_diversity, rand_knapsack_dict_diversity, 
                                            'Random + Knapsack (No Diversity)', target_name, AID_seed
                                        )
                                    except:
                                        temp_bo_knap = pd.read_csv(
                                            new_dir_path + fname + '/all_bo_knapsack.csv', 
                                            header=0
                                        )
                                        temp_bo_knap_diversity = pd.read_csv(
                                            new_dir_path + fname + '/all_bo_knapsack_no_diversity.csv', 
                                            header=0
                                        )
                                        temp_rand_knap = pd.read_csv(
                                            new_dir_path + fname + '/all_rand_knapsack.csv', 
                                            header=0
                                        )
                                        temp_rand_knap_diversity = pd.read_csv(
                                            new_dir_path + fname + '/all_rand_knapsack_no_diversity.csv', 
                                            header=0
                                        )

                                        bo_knapsack_dict = accumulate_similarity_information(
                                            temp_bo_knap, bo_knapsack_dict, 'BO + Knapsack', 
                                            target_name, AID_seed
                                        )
                                        bo_knapsack_dict_diversity = accumulate_similarity_information(
                                            temp_bo_knap_diversity, bo_knapsack_dict_diversity, 
                                            'BO + Knapsack (No Diversity)', target_name, AID_seed
                                        )
                                        rand_knapsack_dict = accumulate_similarity_information(
                                            temp_rand_knap, rand_knapsack_dict, 'Random + Knapsack', 
                                            target_name, AID_seed
                                        )
                                        rand_knapsack_dict_diversity = accumulate_similarity_information(
                                            temp_rand_knap_diversity, rand_knapsack_dict_diversity, 
                                            'Random + Knapsack (No Diversity)', target_name, AID_seed
                                        )

                                elif 'random' in fname:
                                    try:
                                        temp_bo_rand = pd.read_csv(
                                            new_dir_path + fname + '/random/all_bo_random.csv', 
                                            header=0
                                        )
                                        temp_double_rand = pd.read_csv(
                                            new_dir_path + fname + '/random/all_double_random.csv', 
                                            header=0
                                        )

                                        random_dict = accumulate_similarity_information(
                                            temp_bo_rand, random_dict, 'BO + Random', 
                                            target_name, AID_seed
                                        )
                                        double_random_dict = accumulate_similarity_information(
                                            temp_double_rand, double_random_dict, 'Double Random', 
                                            target_name, AID_seed
                                        )
                                    except:
                                        temp_bo_rand = pd.read_csv(
                                            new_dir_path + fname + '/all_bo_random.csv', 
                                            header=0
                                        )
                                        temp_double_rand = pd.read_csv(
                                            new_dir_path + fname + '/all_double_random.csv', 
                                            header=0
                                        )

                                        random_dict = accumulate_similarity_information(
                                            temp_bo_rand, random_dict, 'BO + Random', 
                                            target_name, AID_seed
                                        )
                                        double_random_dict = accumulate_similarity_information(
                                            temp_double_rand, double_random_dict, 'Double Random', 
                                            target_name, AID_seed
                                        )

                                elif 'greedy' in fname:
                                    try:
                                        if 'activity' in fname:
                                            temp_greedy = pd.read_csv(
                                                new_dir_path + fname + '/greedy_activity/all_greedy.csv', 
                                                header=0
                                            )
                                            greedy_activity_dict = accumulate_similarity_information(
                                                temp_greedy, greedy_activity_dict, 'Greedy Activity', 
                                                target_name, AID_seed
                                            )
                                        else:
                                            temp_greedy = pd.read_csv(
                                                new_dir_path + fname + '/greedy_cost/bo_greedy_points.csv', 
                                                header=0
                                            )
                                            greedy_cost_dict = accumulate_similarity_information(
                                                temp_greedy, greedy_cost_dict, 'Greedy Cost', 
                                                target_name, AID_seed
                                            )
                                    except:
                                        if 'activity' in fname:
                                            temp_greedy = pd.read_csv(
                                                new_dir_path + fname + '/all_greedy.csv', 
                                                header=0
                                            )
                                            greedy_activity_dict = accumulate_similarity_information(
                                                temp_greedy, greedy_activity_dict, 'Greedy Activity', 
                                                target_name, AID_seed
                                            )
                                        else:
                                            temp_greedy = pd.read_csv(
                                                new_dir_path + fname + '/all_greedy.csv', 
                                                header=0
                                            )
                                            greedy_cost_dict = accumulate_similarity_information(
                                                temp_greedy, greedy_cost_dict, 'Greedy Cost', 
                                                target_name, AID_seed
                                            )

        # Aggregate all the files from these combos
        dict_list = [bandit_dict, bandit_unaware_dict, greedy_activity_dict, greedy_cost_dict,
                     bo_knapsack_dict, rand_knapsack_dict, bo_knapsack_dict_diversity, 
                     rand_knapsack_dict_diversity, random_dict, double_random_dict]

        method_list = ['per_iteration_sim', 'cumulative_sim', 'per_iteration_count', 'cumulative_count']

        similarity_dict_list, mean_bars, error_bars = get_similarity_dictionaries(
            dict_list, method_list=method_list
        )

        # Indices: 0=per_iteration_sim, 1=cumulative_sim, 2=per_iteration_count, 3=cumulative_count

        # Store final cumulative similarities for summary
        final_similarities = {}
        final_counts = {}
        for baseline in all_baselines:
            if baseline in mean_bars[1] and len(mean_bars[1][baseline]) > 0:
                final_similarities[baseline] = mean_bars[1][baseline][-1]  # Last cumulative sim
            else:
                final_similarities[baseline] = np.nan
            
            if baseline in mean_bars[3] and len(mean_bars[3][baseline]) > 0:
                final_counts[baseline] = mean_bars[3][baseline][-1]  # Last cumulative count
            else:
                final_counts[baseline] = np.nan
        
        best_final_similarities[AID] = final_similarities
        best_final_counts[AID] = final_counts
        best_similarity_means[AID] = {k: np.nanmean(v) if len(v) > 0 else np.nan 
                                       for k, v in mean_bars[1].items()}

        # Create output directory
        output_directory = f'{directory_path}/{AID}/'
        os.makedirs(output_directory + 'charts/', exist_ok=True)

        # Determine max iterations for x-axis
        max_len = max([len(similarity_dict_list[0][key]) for key in similarity_dict_list[0] 
                       if len(similarity_dict_list[0][key]) > 0] or [0])
        index_iterations = list(range(max_len))

        # Plot per-iteration similarities with counts
        per_iteration_title = 'Average Tanimoto Similarity of Actives per Iteration'
        per_iteration_outfile = output_directory + '/charts/similarity_per_iteration.png'
        plot_similarity_with_error(
            similarity_dict_list[0], mean_bars[0], error_bars[0], 
            per_iteration_outfile, index_iterations, 
            'Iterations', 'Average Tanimoto Similarity', 
            title=per_iteration_title,
            count_mean_dict=mean_bars[2], count_error_dict=error_bars[2]
        )

        # Plot cumulative similarities with counts
        cumulative_title = 'Cumulative Average Tanimoto Similarity of Actives'
        cumulative_outfile = output_directory + '/charts/cumulative_similarity.png'
        plot_similarity_with_error(
            similarity_dict_list[1], mean_bars[1], error_bars[1], 
            cumulative_outfile, index_iterations, 
            'Iterations', 'Cumulative Average Tanimoto Similarity', 
            title=cumulative_title,
            count_mean_dict=mean_bars[3], count_error_dict=error_bars[3]
        )

        # Save per-iteration data to CSV
        per_iter_csv = output_directory + '/charts/per_iteration_similarity_data.csv'
        save_similarity_csv(
            mean_bars[0], error_bars[0], mean_bars[2], error_bars[2],
            per_iter_csv, metric_name='per_iteration_similarity'
        )

        # Save cumulative data to CSV
        cumulative_csv = output_directory + '/charts/cumulative_similarity_data.csv'
        save_similarity_csv(
            mean_bars[1], error_bars[1], mean_bars[3], error_bars[3],
            cumulative_csv, metric_name='cumulative_similarity'
        )

        print(f"Plots and CSVs saved to {output_directory}/charts/")

    # Write summary stats to files
    os.makedirs(directory_path + 'summary/', exist_ok=True)

    final_sim_df = pd.DataFrame.from_dict(best_final_similarities, orient='index')
    final_count_df = pd.DataFrame.from_dict(best_final_counts, orient='index')
    mean_sim_df = pd.DataFrame.from_dict(best_similarity_means, orient='index')
    
    final_sim_df.to_csv(directory_path + 'summary/final_cumulative_similarities.csv', index=True)
    final_count_df.to_csv(directory_path + 'summary/final_cumulative_counts.csv', index=True)
    mean_sim_df.to_csv(directory_path + 'summary/mean_similarities.csv', index=True)

    # Combined summary with both similarity and counts
    combined_summary = {}
    for aid in best_final_similarities.keys():
        combined_summary[aid] = {}
        for baseline in all_baselines:
            sim_val = best_final_similarities[aid].get(baseline, np.nan)
            count_val = best_final_counts[aid].get(baseline, np.nan)
            combined_summary[aid][f'{baseline}_similarity'] = sim_val
            combined_summary[aid][f'{baseline}_count'] = count_val
    
    combined_df = pd.DataFrame.from_dict(combined_summary, orient='index')
    combined_df.to_csv(directory_path + 'summary/combined_similarity_and_counts.csv', index=True)

    print(f"\nSummary files saved to {directory_path}summary/")
    print("Done!")