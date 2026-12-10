'''
The main results aggregation code used in the main experiments. The plots from this code, and the two jupyter notebooks analyze_results.ipynb and additional_result_analysis.ipynb
are the plots used in the main text. 

USAGE:
python aggregate_results.py --directory D:/Gitter_Lab/discrete_bo/updated_pipeline_runs/varied_costs/

python aggregate_results.py --directory D:/Gitter_Lab/discrete_bo/updated_pipeline_runs/total_budget/

python aggregate_results.py --directory D:/Gitter_Lab/discrete_bo/updated_pipeline_runs/uniform_costs/

'''


import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib.legend import _get_legend_handles_labels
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
from collections import defaultdict


warnings.simplefilter(action='ignore', category=DtypeWarning)


MIN_SEED_FRACTION = 0.8

AID_LABELS = {
    'AID_2417':    'AID 2417 - polypyrimidine tract-binding protein',
    'AID_881':     'AID 881 - lipoxygenase ALOX15B',
    'AID_902':     'AID 902 - tumor antigen p53',
    'AID_1645851': 'AID 1645851 - IP6K1',
    'AID_1454':    'AID 1454 - MAPK1',
    'AID_1671188': 'AID 1671188 - GPT2',
    'AID_1671194': 'AID 1671194 - SNCA',
    'AID_1745857': 'AID 1745857 - D1Y31_gp1',
}

def aid_label(aid):
    """Display title for an assay; falls back to the raw id for any AID not in the dict."""
    return AID_LABELS.get(aid, aid)


def plot_multi_values_line_sample(value_dict, mean_bars, error_bars, output_file, aid_list, x_label, y_label, aid_rename=None, title=None, graph_type='max', legend_loc='bottom'):
    markers = ['o', 'x', 's', 'P', '*', 'D', 'v', '.', '2', 'p', 'h', '8']
    colors = mpl.colormaps['tab10'].colors
    n_rows, n_cols = 2, 2
    fig, ax = plt.subplots(n_rows, n_cols, figsize=(34, 16))
    # Reserve space on the right for the legend
    if(legend_loc == 'right'):
        plt.subplots_adjust(right=0.72, hspace=0.45, wspace=0.15)
    elif(legend_loc == 'bottom'):
        plt.subplots_adjust(top=0.92, bottom=0.04, hspace=0.15, wspace=0.07)

    aid_no = 0   # current row within column
    row_no = 0   # current column
    n_series = None  # determined on first AID

    for AID, value in value_dict.items():
        if(AID not in aid_list):
            continue
        max_len = max(len(v) for v in value_dict[AID].values())
        x_base = np.arange(1, max_len + 1)
        names = list(value_dict[AID].keys())
        n_series = len(names)
        width = 0.8 / n_series

        if graph_type == 'max':
            for i, name in enumerate(names):
                try:
                    vals = value_dict[AID][name]
                    x = x_base[:len(vals)]# + (i - (n_series - 1) / 2) * width
                    ax[aid_no][row_no].plot(x, vals, marker=markers[i], color=colors[i], label=name, linewidth=4)
                    mask = ~np.isnan(mean_bars[AID][name])
                except:
                    continue

        elif graph_type == 'mean':
            for i, name in enumerate(names):
                try:
                    vals = mean_bars[AID][name]
                    x = x_base[:len(vals)]# + (i - (n_series - 1) / 2) * width
                    ax[aid_no][row_no].plot(x, vals, marker=markers[i], color=colors[i], label=name, linewidth=4)
                    mask = ~np.isnan(mean_bars[AID][name])
                    ax[aid_no][row_no].errorbar(
                        x[:len(mean_bars[AID][name][mask])],
                        mean_bars[AID][name][mask],
                        yerr=error_bars[AID][name][mask],
                        color='black', linestyle='none', marker='o'
                    )
                    
                except:
                    continue

        if(aid_rename is not None):
            ax[aid_no][row_no].set_title(aid_label(AID), fontsize=28)
        else:
            ax[aid_no][row_no].set_title(aid_label(AID), fontsize=27)
        ax[aid_no][row_no].tick_params(axis='both', which='major', labelsize=24)

        # Only label border subplots
        if aid_no == n_rows - 1:          # bottom row of each column
            ax[aid_no][row_no].set_xlabel(x_label, fontsize=27)
        if row_no == 0:                   # left column only
            ax[aid_no][row_no].set_ylabel(y_label, fontsize=27)

        aid_no += 1
        if aid_no % n_rows == 0 and aid_no != 0:
            row_no += 1
            aid_no = 0

    # Single shared legend outside the plot area, to the right
    handles, labels = next(
        (ax[r][c].get_legend_handles_labels()
        for r in range(n_rows) for c in range(n_cols)
        if ax[r][c].get_legend_handles_labels()[0]),
        ([], [])
    )

    if(legend_loc == 'right'):
        fig.legend(
            handles, labels,
            loc='center left',
            bbox_to_anchor=(0.73, 0.5),   # must be > right= value
            fontsize=16,
            frameon=True
        )
    elif(legend_loc == 'bottom'):
        fig.legend(
            handles, labels,
            loc='upper center',
            bbox_to_anchor=(0.5, 0.0),
            ncol=(n_series // 2) + 1,          # spread entries horizontally
            fontsize=30,
            frameon=True
        )

    if(title != None):
        fig.suptitle(title, fontsize=38)

    # And critically — your savefig MUST use bbox_inches='tight':
    plt.savefig(output_file, bbox_inches='tight', dpi=150)
    plt.close()



def plot_multi_values_line(value_dict, mean_bars, error_bars, output_file, index_iterations, x_label, y_label, title=None, graph_type='max', legend_loc='bottom'):
    markers = ['o', 'x', 's', 'P', '*', 'D', 'v', '.', '2', 'p', 'h', '8']
    colors = mpl.colormaps['tab10'].colors
    n_rows, n_cols = 4, 2
    fig, ax = plt.subplots(n_rows, n_cols, figsize=(34, 16))
    # Reserve space on the right for the legend
    if(legend_loc == 'right'):
        plt.subplots_adjust(right=0.72, hspace=0.45, wspace=0.15)
    elif(legend_loc == 'bottom'):
        plt.subplots_adjust(top=0.92, bottom=0.04, hspace=0.35, wspace=0.07)

    aid_no = 0   # current row within column
    row_no = 0   # current column
    n_series = None  # determined on first AID

    for AID, value in value_dict.items():
        max_len = max(len(v) for v in value_dict[AID].values())
        x_base = np.arange(1, max_len + 1)
        names = list(value_dict[AID].keys())
        n_series = len(names)
        width = 0.8 / n_series

        if graph_type == 'max':
            for i, name in enumerate(names):
                try:
                    vals = value_dict[AID][name]
                    x = x_base[:len(vals)] + (i - (n_series - 1) / 2) * width
                    ax[aid_no][row_no].plot(x, vals, marker=markers[i], color=colors[i], label=name)
                    mask = ~np.isnan(mean_bars[AID][name])
                except:
                    continue

        elif graph_type == 'mean':
            for i, name in enumerate(names):
                try:
                    vals = mean_bars[AID][name]
                    x = x_base[:len(vals)] + (i - (n_series - 1) / 2) * width
                    ax[aid_no][row_no].plot(x, vals, marker=markers[i], color=colors[i], label=name)
                    mask = ~np.isnan(mean_bars[AID][name])
                    ax[aid_no][row_no].errorbar(
                        x[:len(mean_bars[AID][name][mask])],
                        mean_bars[AID][name][mask],
                        yerr=error_bars[AID][name][mask],
                        color='black', linestyle='none', marker='o'
                    )
                    
                except:
                    continue

        ax[aid_no][row_no].set_title(aid_label(AID), fontsize=24)
        ax[aid_no][row_no].tick_params(axis='both', which='major', labelsize=20)

        # Only label border subplots
        if aid_no == n_rows - 1:          # bottom row of each column
            ax[aid_no][row_no].set_xlabel(x_label, fontsize=24)
        if row_no == 0:                   # left column only
            ax[aid_no][row_no].set_ylabel(y_label, fontsize=24)

        aid_no += 1
        if aid_no % n_rows == 0 and aid_no != 0:
            row_no += 1
            aid_no = 0

    # Single shared legend outside the plot area, to the right
    handles, labels = next(
        (ax[r][c].get_legend_handles_labels()
        for r in range(n_rows) for c in range(n_cols)
        if ax[r][c].get_legend_handles_labels()[0]),
        ([], [])
    )

    if(legend_loc == 'right'):
        fig.legend(
            handles, labels,
            loc='center left',
            bbox_to_anchor=(0.73, 0.5),   # must be > right= value
            fontsize=16,
            frameon=True
        )
    elif(legend_loc == 'bottom'):
        fig.legend(
            handles, labels,
            loc='upper center',
            bbox_to_anchor=(0.5, 0.0),
            ncol=(n_series // 2) + 1,          # spread entries horizontally
            fontsize=24,
            frameon=True
        )

    if(title != None):
        fig.suptitle(title, fontsize=35)

    # And critically — your savefig MUST use bbox_inches='tight':
    plt.savefig(output_file, bbox_inches='tight', dpi=150)
    plt.close()

def plot_values_with_error_bar(value_dict, mean_bars, error_bars, output_file, index_iterations, x_label, y_label, title=None, graph_type='max'):
    ''' Plotting all the dictionary values from the runs'''
    markers = ['o', 'x', 's', 'P', '*', 'D', 'v', '.', '2', 'p', 'h', '8']
    colors = mpl.colormaps['tab10'].colors 
    max_len = max(len(v) for v in value_dict.values())
    x_base = np.arange(1, max_len + 1)
    names = list(value_dict.keys())
    n_series = len(names)
    width = 0.8 / n_series   # total bar width 0.8 split among series
    plt.figure(figsize=(16, 8))
    if(graph_type == 'max'):
        for i, name in enumerate(names):
            try:
                vals = value_dict[name]
                #vals = mean_bars[name]
                x = x_base[:len(vals)] + (i - (n_series-1)/2) * width   # center groups on integer ticks
                plt.bar(x, vals, width=width, color=colors[i], label=name)
                # mask = ~np.isnan(mean_bars[name])
                # plt.errorbar(x[:len(mean_bars[name][mask])], mean_bars[name][mask], yerr=error_bars[name][mask], color='black', linestyle='none', marker='o')
            except:
                continue

    elif(graph_type == 'mean'):
        for i, name in enumerate(names):
            try:
                #vals = value_dict[name]
                vals = mean_bars[name]
                x = x_base[:len(vals)] + (i - (n_series-1)/2) * width   # center groups on integer ticks
                plt.bar(x, vals, width=width, color=colors[i], label=name)
                mask = ~np.isnan(mean_bars[name])
                plt.errorbar(x[:len(mean_bars[name][mask])], mean_bars[name][mask], yerr=error_bars[name][mask], color='black', linestyle='none', marker='o')
            except:
                continue

    plt.xlabel(x_label)
    plt.ylabel(y_label)
    if(title != None):
        plt.title(title)
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    plt.tight_layout()
    plt.savefig(output_file)
    #plt.show()
    plt.close()

#    plot_values_with_error(cum_sum_dicts[i], cum_sum_means[i], cum_sum_errors[i], total_actives_outfile, index_iterations, 'Iterations', 
#                     'Number of Actives', title=total_actives_title, graph_type='bar')

    # all_aid_cum_sum_dict = defaultdict()
    # all_aid_cum_sum_means = defaultdict()
    # all_aid_cum_sum_errors = defaultdict()
    # all_aid_cum_sum_index_iterations = defaultdict()
def plot_values_with_error_all(value_dict, mean_bars, error_bars, output_file, x_label, y_label, title=None, graph_type='max', legend_loc = 'bottom'):
    ''' Plotting all the dictionary values from the runs'''
    markers = ['o', 'x', 's', 'P', '*', 'D', 'v', '.', '2', 'p', 'h', '8']
    colors = mpl.colormaps['tab10'].colors
    n_rows, n_cols = 4, 2
    fig, ax = plt.subplots(n_rows, n_cols, figsize=(34, 16))
    # Reserve space on the right for the legend
    if(legend_loc == 'right'):
        plt.subplots_adjust(top=0.93, right=0.72, hspace=0.35, wspace=0.08)
    elif(legend_loc == 'bottom'):
        plt.subplots_adjust(top=0.93, bottom=0.05, hspace=0.35, wspace=0.07)

    aid_no = 0   # current row within column
    row_no = 0   # current column
    n_series = None  # determined on first AID

    for AID, value in value_dict.items():
        max_len = max(len(v) for v in value_dict[AID].values())
        x_base = np.arange(1, max_len + 1)
        names = list(value_dict[AID].keys())
        n_series = len(names)
        width = 0.8 / n_series

        if graph_type == 'max':
            for i, name in enumerate(names):
                try:
                    vals = value_dict[AID][name]
                    x = x_base[:len(vals)] + (i - (n_series - 1) / 2) * width
                    ax[aid_no][row_no].bar(x, vals, width=width, color=colors[i], label=name)
                    mask = ~np.isnan(mean_bars[AID][name])
                except:
                    continue

        elif graph_type == 'mean':
            for i, name in enumerate(names):
                try:
                    vals = mean_bars[AID][name]
                    x = x_base[:len(vals)] + (i - (n_series - 1) / 2) * width
                    ax[aid_no][row_no].bar(x, vals, width=width, color=colors[i], label=name)
                    mask = ~np.isnan(mean_bars[AID][name])
                    ax[aid_no][row_no].errorbar(
                        x[:len(mean_bars[AID][name][mask])],
                        mean_bars[AID][name][mask],
                        yerr=error_bars[AID][name][mask],
                        color='black', linestyle='none', marker='o'
                    )
                except:
                    continue

        ax[aid_no][row_no].set_title(aid_label(AID), fontsize=18)
        ax[aid_no][row_no].tick_params(axis='both', which='major', labelsize=13)

        # Only label border subplots
        if aid_no == n_rows - 1:          # bottom row of each column
            ax[aid_no][row_no].set_xlabel(x_label, fontsize=15)
        if row_no == 0:                   # left column only
            ax[aid_no][row_no].set_ylabel(y_label, fontsize=15)

        aid_no += 1
        if aid_no % n_rows == 0 and aid_no != 0:
            row_no += 1
            aid_no = 0

    # Single shared legend outside the plot area, to the right
    handles, labels = next(
        (ax[r][c].get_legend_handles_labels()
        for r in range(n_rows) for c in range(n_cols)
        if ax[r][c].get_legend_handles_labels()[0]),
        ([], [])
    )

    if(legend_loc == 'right'):
        fig.legend(
            handles, labels,
            loc='center left',
            bbox_to_anchor=(0.73, 0.5),   # must be > right= value
            fontsize=16,
            frameon=True
        )
    elif(legend_loc == 'bottom'):
        fig.legend(
            handles, labels,
            loc='upper center',
            bbox_to_anchor=(0.5, 0.0),
            ncol=n_series,          # spread entries horizontally
            fontsize=16,
            frameon=True
        )

    if(title != None):
        fig.suptitle(title, fontsize=30)

    # And critically — your savefig MUST use bbox_inches='tight':
    plt.savefig(output_file, bbox_inches='tight', dpi=150)
    plt.close()
        


    # #fig.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    # lines_labels = [ax.get_legend_handles_labels() for ax in fig.axes]
    # lines, labels = [sum(lol, []) for lol in zip(*lines_labels)]
    # fig.legend(lines, list(set(labels)), loc='center left', bbox_to_anchor=(1, 0.5))
    # #fig.legend(*_get_legend_handles_labels(fig.axes), loc='center left', bbox_to_anchor=(1, 0.5))
    # fig.tight_layout()
    # fig.savefig(output_file)
    # #plt.show()
    # plt.close()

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

        non_na_iteration_df.drop_duplicates(subset=['Canon_SMILES'], keep='first')

        unique_pos_retrieved.append(sum(non_na_iteration_df[target_name]))

        total_canon_dataframe = pd.concat([total_canon_dataframe, non_na_iteration_df])
        #print('Total Canon DF: %s'%(total_canon_dataframe))
        total_unique_retrieved.append(total_canon_dataframe[target_name].cumsum().max())


    return unique_pos_retrieved



def _coverage_mask(values_array, min_seed_fraction=MIN_SEED_FRACTION):
    '''
    values_array: (n_seeds, n_iterations), NaN where a seed had no data at that iteration.
    Returns a boolean array over iterations: True where enough seeds contributed.
    '''
    n_seeds = values_array.shape[0]
    n_valid = np.sum(~np.isnan(values_array), axis=0)
    return (n_valid / n_seeds) >= min_seed_fraction


def calculate_mean_and_error(data_dict, min_seed_fraction=MIN_SEED_FRACTION, ddof=1):
    """
    Calculate mean and standard error across seeds for each experiment.

    data_dict: {experiment: {seed: [counts]}}

    Iterations where fewer than `min_seed_fraction` of seeds have data are set to NaN
    in both mean and error, rather than being averaged over whatever handful of seeds
    happen to still be running. Without this, the last iteration is often n=1 -- a single
    lucky long-running seed plotted as if it were a population mean, with a std of 0 so
    the error bar visually disappears.

    ddof=1 (sample std) rather than numpy's default ddof=0 (population std). These are
    12 seeds sampled from a stochastic process, not the whole population, so ddof=1 is
    the correct estimator. This will make error bars slightly LARGER than your current
    figures -- set ddof=0 if you need to reproduce the old output exactly.
    """
    means = {}
    errors = {}

    for experiment, seeds_dict in data_dict.items():
        all_values = list(seeds_dict.values())
        if not all_values:
            continue

        max_len = max(len(v) for v in all_values)
        padded_values = [list(v) + [np.nan] * (max_len - len(v)) for v in all_values]
        values_array = np.array(padded_values, dtype=float)

        n_valid = np.sum(~np.isnan(values_array), axis=0)
        keep = _coverage_mask(values_array, min_seed_fraction)
        # std is undefined for a single observation; guard independently of the fraction
        keep = keep & (n_valid > ddof)

        mean = np.nanmean(values_array, axis=0)
        std = np.nanstd(values_array, axis=0, ddof=ddof)
        sem = std / np.sqrt(n_valid)

        means[experiment] = np.where(keep, mean, np.nan)
        errors[experiment] = np.where(keep, sem, np.nan)

    return means, errors



def _cumsum_until_nan(values):
    '''
    Cumulative sum that stops at the first NaN instead of propagating it (np.cumsum) or
    silently treating it as zero (np.nancumsum). nancumsum would flat-line the curve past
    the coverage cutoff, which looks like a real plateau rather than absent data.
    '''
    values = np.asarray(values, dtype=float)
    out = np.full(values.shape, np.nan)
    invalid = np.isnan(values)
    first_nan = int(np.argmax(invalid)) if invalid.any() else len(values)
    out[:first_nan] = np.cumsum(values[:first_nan])
    return out

def get_dictionaries(value_dict, 
                     baseline_list=['Bandit', 'Bandit Unaware', 'Greedy Activity', 'Greedy Cost', 
                                    'Knapsack', 'Random + Knapsack', 'Knapsack (ND)', 
                                    'Random + Knapsack (No Diversity)', 'BO + Random', 'Random + Random'] ,
                     method_list = ['total', 'unique', 'mean_price', 'max_price']):
    '''Return the dictionaries for each method listed'''
    ## retrieved_dict['Bandit] = {key: count for key, count in bandit_dict.items() if 'total' in key}

    total_dicts = [{} for _ in method_list]
    total_cum_sum_dicts = [{} for _ in range(1)]
    
    plot_mean_dicts = [{} for _ in method_list]
    cum_sum_dicts = [{} for _ in range(1)]

    error_bar_means_dicts = [{} for _ in method_list]
    error_bar_errors_dicts = [{} for _ in method_list]
    cum_sum_means = [{} for _ in range(1)]
    cum_sum_errors = [{} for _ in range(1)]
    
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
            temp_df = pd.DataFrame({k: pd.Series(v)
                                    for k, v in total_dicts[i][baseline_list[j]].items()})
            if temp_df.empty:
                plot_mean_dicts[i][baseline_list[j]] = np.array([])
                if method_list[i] in ('total', 'unique'):
                    cum_sum_dicts[i][baseline_list[j]] = np.array([])
                continue

            # (n_iterations, n_seeds) -> transpose to (n_seeds, n_iterations) for the mask helper
            values_array = temp_df.to_numpy(dtype=float).T
            keep = _coverage_mask(values_array, MIN_SEED_FRACTION)

            row_means = temp_df.mean(axis=1, skipna=True).to_numpy(dtype=float)
            averages = np.where(keep, row_means, np.nan)

            plot_mean_dicts[i][baseline_list[j]] = averages
            if method_list[i] in ('total', 'unique'):
                cum_sum_dicts[i][baseline_list[j]] = _cumsum_until_nan(averages)

    
    return plot_mean_dicts, error_bar_means_dicts, error_bar_errors_dicts, cum_sum_dicts, cum_sum_means, cum_sum_errors

def get_iteration_times(results, iterations):
    ''' Gets all the time to ship information from the results '''
    mean_time, max_time = [], []
    non_zero_results = results[results['time_days'] != 0]
    for i in range(int(iterations)):
        iteration_df = non_zero_results[non_zero_results['Iteration'] == i]

        mean_time.append(non_zero_results[non_zero_results['Iteration'] == i]['time_days'].mean())
        max_time.append(non_zero_results[non_zero_results['Iteration'] == i]['time_days'].max())

    return mean_time, max_time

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
    mean_time, max_time = get_iteration_times(dataframe, max(dataframe['Iteration']+1))

    cluster_dict = dict(Counter(cluster_dict) + Counter(get_cluster_actives(dataframe, target_name, cluster_column)))
    most_retrieved = max(np.asarray(retrieved).cumsum())

    return retrieved, unique_retrieved, mean_price, max_price, iteration_milestones, cluster_dict, most_retrieved, mean_time, max_time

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
        most_retrieved,
        mean_time, max_time
    ) = get_information(dataframe, target_name, cost_milestones, cluster_actives, cluster_column)
    baseline_dict[AID_seed + '_total'] = retrieved
    baseline_dict[AID_seed + '_unique'] = unique_retrieved
    baseline_dict[AID_seed + '_mean_price'] = mean_price
    baseline_dict[AID_seed + '_max_price'] = max_price
    baseline_dict[AID_seed + '_mean_time'] = mean_time
    baseline_dict[AID_seed + '_max_time'] = max_time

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

def add_total_values(dataframe, active_counts_dict, summary=False):

    if(summary == False):
        dataframe['Total Active Count'] = [0 for i in range(len(dataframe))]
        for index, row in dataframe.iterrows():
            dataframe.loc[index, 'Total Active Count'] = active_counts_dict[index]

        return dataframe
    else:
        dataframe['Total Active Count'] = [0 for i in range(len(dataframe))]
        for index, row in dataframe.iterrows():
            dataframe.loc[index, 'Total Active Count'] = active_counts_dict[row['AID']]

        return dataframe

#directory_path = 'C:/Users/ryank/Gitter_lab/prototype_pipeline/discrete_bo/first_run_outputs/'

if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument('--directory', action='store', dest='directory', required=True)
    parser.add_argument('--cluster_column', action='store', dest='cluster_column', required=False, default='Cluster')
    parser.add_argument('--target', action='store', dest='target', required=False, default='PUBCHEM_ACTIVITY_OUTCOME')
    parser.add_argument('--alien_directory', type=str, default='D:/Gitter_Lab/discrete_bo/updated_alien/')

    given_args = parser.parse_args()
    
    directory_path = given_args.directory
    target_name = given_args.target
    cluster_column = given_args.cluster_column
    alien_dir = given_args.alien_directory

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
        if('AID' not in file):
            continue
        if(os.path.isdir(directory_path + file)):
            for fname in os.listdir(directory_path + file):
                combo = '_'.join(fname.split('_')[0:2])
                all_combos.append(combo)

    counter_combos = {key: count for key, count in Counter(all_combos).items() if count > high_threshold}
    valuable_aids = list(counter_combos.keys())

    baselines = ['bandit', 'bandit_unaware', 'knapsack', 'random', 'greedy_cost', 'greedy_activity']
    # all_baselines = ['Bandit', 'Bandit Unaware', 'Knapsack', 'Random + Knapsack', 'Knapsack (ND)','Random + Knapsack (No Diversity)' ,
    #                 'BO + Random','Double Random' ,'Greedy Cost', 'Greedy Activity']
    all_baselines = ['Bandit', 'Bandit Unaware', 'Knapsack',  'Knapsack (ND)',
                    'BO + Random','Double Random', 'Greedy Cost', 'Greedy Activity' , 'ALIEN']
    # all_baselines = ['Bandit', 'Bandit Unaware', 'Knapsack',  'Knapsack (ND)',
    #                 'BO + Random','Double Random' ,'Greedy Cost', 'Greedy Activity']
    column_names = [f'iter_{i}' for i in range(25)]
    cost_milestones = [5000,10000,25000,50000,75000]

    sampled_aid_list = ['AID_2417', "AID_881", 'AID_902', 'AID_1645851']

    all_total_actives = {
        'AID_1454' : 241,
        'AID_1645851' : 384,
        'AID_1671188' : 48,
        'AID_1671194' : 60,
        'AID_1745857' : 237,
        'AID_2417' : 2931,
        'AID_881' : 374,
        'AID_902' : 820
    }

    best_methods = {}
    best_method_means = {}
    all_cluster_actives = {}
    best_threshold = 0.1

    best_iter_means = {}
    best_iter_maxes = {}

    cost_per_iter_mean = {}
    cost_iter_mean_bars = {}
    cost_iter_error_bars = {}
    cost_per_iter_max = {}

    time_per_iter_mean = {}
    time_iter_mean_bars = {}
    time_iter_error_bars = {}
    time_per_iter_max = {}

    mean_cost_all_iters = {}
    max_cost_all_iters = {}
    mean_time_all_iters = {}
    max_time_all_iters = {}

    ## Meant for keeping track of all AID values for a single plot
    all_aid_cum_sum_dict = defaultdict()
    all_aid_cum_sum_means = defaultdict()
    all_aid_cum_sum_errors = defaultdict()
    all_aid_cum_sum_index_iterations = defaultdict()

    aid_relative_cum_sum_dict = defaultdict()
    aid_relative_cum_sum_means = defaultdict()
    aid_relative_cum_sum_errors = defaultdict()
    
    random_seeds = set()

    for AID in valuable_aids:
        if(AID == 'charts'):
            continue
        print('##########################################')
        print(AID)
        print('##########################################\n')

        cluster_actives = {}
        highest_retrieved_dict = {key : [] for key in all_baselines}

        alien_dict = {}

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
                        if(AID_seed == 'charts'):
                            continue
                        random_seeds.add(AID_seed.split('_')[-1])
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

                                        ## Knapsack
                                        bo_knapsack_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(temp_bo_knap, bo_knapsack_dict, all_iteration_milestones, highest_retrieved_dict, 'Knapsack', 
                                                                                                    target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)

                                        ## Knapsack (ND)
                                        bo_knapsack_dict_diversity, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(temp_bo_knap_diversity, bo_knapsack_dict_diversity, all_iteration_milestones, highest_retrieved_dict, 
                                                                                                                                        'Knapsack (ND)', target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)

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


                                        ## Knapsack
                                        bo_knapsack_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(temp_bo_knap, bo_knapsack_dict, all_iteration_milestones, highest_retrieved_dict, 'Knapsack', 
                                                                                                    target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)

                                        ## Knapsack (ND)
                                        bo_knapsack_dict_diversity, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(temp_bo_knap_diversity, bo_knapsack_dict_diversity, all_iteration_milestones, highest_retrieved_dict, 
                                                                                                                                        'Knapsack (ND)', target_name, cost_milestones, cluster_actives, cluster_column, AID_seed)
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
        '''ALIEN GOES HERE'''
        alien_subdir = os.path.join(alien_dir, AID)

        for alien_seed in os.listdir(alien_subdir):
            seed = alien_seed.split('_')[-1]
            # if seed in random_seeds:
            alien_AID_seed = f'{AID}_{seed}' 
            alien_file = pd.read_csv(os.path.join(alien_subdir, alien_AID_seed, 'all_molecules_selected.csv'), header=0)

            ## Intiializing random clusters
            alien_file['Cluster'] = 0
            alien_dict, all_iteration_milestones, cluster_actives, highest_retrieved_dict = accumulate_information(alien_file, alien_dict, all_iteration_milestones, highest_retrieved_dict, 'ALIEN', 
                                                                                                    target_name, cost_milestones, cluster_actives, cluster_column, alien_AID_seed)
            # else:
            #     continue


            

        ## Aggregate all the files from these combos into one 
                            
        # dict_list = [bandit_dict, bandit_unaware_dict, greedy_activity_dict, greedy_cost_dict,
        #             bo_knapsack_dict, rand_knapsack_dict, bo_knapsack_dict_diversity, rand_knapsack_dict_diversity,
        #             random_dict, double_random_dict]
        
        dict_list = [
            bandit_dict,               # 'Bandit'
            bandit_unaware_dict,       # 'Bandit Unaware'
            bo_knapsack_dict,          # 'Knapsack'
            bo_knapsack_dict_diversity,# 'Knapsack (ND)'
            random_dict,               # 'BO + Random'
            double_random_dict,        # 'Double Random'
            greedy_cost_dict,          # 'Greedy Cost'
            greedy_activity_dict,      # 'Greedy Activity'
            alien_dict,                # ALIEN
        ]

        # dict_list = [
        #     bandit_dict,               # 'Bandit'
        #     bandit_unaware_dict,       # 'Bandit Unaware'
        #     bo_knapsack_dict,          # 'Knapsack'
        #     bo_knapsack_dict_diversity,# 'Knapsack (ND)'
        #     random_dict,               # 'BO + Random'
        #     double_random_dict,        # 'Double Random'
        #     greedy_cost_dict,          # 'Greedy Cost'
        #     greedy_activity_dict,      # 'Greedy Activity'
        # ]


        #method_list = ['total', 'unique', 'mean_price', 'max_price']
        method_list = ['total', 'mean_price', 'max_price', 'mean_time', 'max_time']

        ## Track iterations completed per method across seeds
        _method_dicts = {
            'Bandit':                      bandit_dict,
            'Bandit Unaware':              bandit_unaware_dict,
            'Knapsack':               bo_knapsack_dict,
            'Knapsack (ND)':bo_knapsack_dict_diversity,
            'BO + Random':                 random_dict,
            'Double Random':               double_random_dict,
            'Greedy Cost':                 greedy_cost_dict,
            'Greedy Activity':             greedy_activity_dict,
            'ALIEN' : alien_dict
        }
        # _method_dicts = {
        #     'Bandit':                      bandit_dict,
        #     'Bandit Unaware':              bandit_unaware_dict,
        #     'Knapsack':               bo_knapsack_dict,
        #     'Knapsack (ND)':bo_knapsack_dict_diversity,
        #     'BO + Random':                 random_dict,
        #     'Double Random':               double_random_dict,
        #     'Greedy Cost':                 greedy_cost_dict,
        #     'Greedy Activity':             greedy_activity_dict,
        # }
        _iters_per_method = {}
        for _method_name, _d in _method_dicts.items():
            _seed_iters = [len(v) for k, v in _d.items() if k.endswith('_total')]
            if _seed_iters:
                _iters_per_method[_method_name] = _seed_iters
        best_iter_means[AID] = {m: np.mean(vals) for m, vals in _iters_per_method.items()}
        best_iter_maxes[AID] = {m: int(np.max(vals)) for m, vals in _iters_per_method.items()}

        retrieved_dict_list, mean_bars, error_bars, cum_sum_dicts, cum_sum_means, cum_sum_errors = get_dictionaries(dict_list, baseline_list=all_baselines, method_list=method_list)
        # print(mean_bars)
        # print(len(mean_bars))
        # sys.exit()
        all_cluster_actives[AID] = cluster_actives
        # try:
        best_methods[AID] = {key : (value if len(value) == 0 else max(value)) for key, value in highest_retrieved_dict.items()} #highest_retrieved_dict
        best_method_means[AID] = {key : (value if len(value) == 0 else max(value)) for key, value in cum_sum_means[0].items()}
        # except:

        for i in range(len(method_list)):
            if(method_list[i] == 'mean_price'):
                cost_per_iter_mean[AID] = {key : value for key, value in retrieved_dict_list[i].items()}
                cost_iter_mean_bars[AID] = {key : value for key, value in mean_bars[i].items()}
                cost_iter_error_bars[AID] = {key : value for key, value in error_bars[i].items()}

                mean_cost_all_iters[AID] = {key : (value if len(value) == 0 else np.mean(value)) for key, value in retrieved_dict_list[i].items()}
            elif(method_list[i] == 'max_price'):
                cost_per_iter_max[AID] = {key : value for key, value in retrieved_dict_list[i].items()}

                max_cost_all_iters[AID] = {key : (value if len(value) == 0 else np.mean(value)) for key, value in retrieved_dict_list[i].items()}
            elif(method_list[i] == 'mean_time'):
                time_per_iter_mean[AID] = {key : value for key, value in retrieved_dict_list[i].items()}
                time_iter_mean_bars[AID] = {key : value for key, value in mean_bars[i].items()}
                time_iter_error_bars[AID] = {key : value for key, value in error_bars[i].items()}

                mean_time_all_iters[AID] = {key : (value if len(value) == 0 else np.mean(value)) for key, value in retrieved_dict_list[i].items()}
            elif(method_list[i] == 'max_time'):
                time_per_iter_max[AID] = {key : value for key, value in retrieved_dict_list[i].items()}

                max_time_all_iters[AID] = {key : (value if len(value) == 0 else np.mean(value)) for key, value in retrieved_dict_list[i].items()}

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

                    all_aid_cum_sum_dict[AID] = cum_sum_dicts[i]
                    all_aid_cum_sum_means[AID] = cum_sum_means[i]
                    all_aid_cum_sum_errors[AID] = cum_sum_errors[i]
                    all_aid_cum_sum_index_iterations[AID] = index_iterations

                    # aid_relative_cum_sum_dict[AID] = cum_sum_dicts[i] / all_total_actives[AID]
                    # aid_relative_cum_sum_means[AID] = cum_sum_means[i] / all_total_actives[AID]
                    # aid_relative_cum_sum_errors[AID] = cum_sum_errors[i] / all_total_actives[AID]

                    ## Max values
                    per_iteration_actives_title = 'Max Actives Retrieved at each Iteration'
                    total_actives_title = 'Cumulative Max Actives Retrieved by Iteration'
                    per_iteration_outfile = output_directory + '/charts/positive_retrieved_per_iteration_max.png'
                    total_actives_outfile = output_directory + '/charts/total_positive_retrieved_per_iteration_max.png'
                    plot_values_with_error_bar(cum_sum_dicts[i], cum_sum_means[i], cum_sum_errors[i], total_actives_outfile, index_iterations, 'Iterations', 
                                        'Number of Actives', title=total_actives_title, graph_type='max')

                    plot_values_with_error_bar(retrieved_dict_list[i], mean_bars[i], error_bars[i], per_iteration_outfile, index_iterations, 'Iterations', 
                                        'Number of Actives', title=per_iteration_actives_title, graph_type='max')
                    
                    ### Mean values
                    per_iteration_actives_title_mean = 'Mean Actives Retrieved at each Iteration'
                    total_actives_title_mean = 'Cumulative Mean Actives Retrieved by Iteration'
                    per_iteration_outfile_mean = output_directory + '/charts/positive_retrieved_per_iteration_means.png'
                    total_actives_outfile_mean = output_directory + '/charts/total_positive_retrieved_per_iteration_means.png'
                    plot_values_with_error_bar(cum_sum_dicts[i], cum_sum_means[i], cum_sum_errors[i], total_actives_outfile_mean, index_iterations, 'Iterations', 
                                        'Number of Actives', title=total_actives_title_mean, graph_type='mean')

                    plot_values_with_error_bar(retrieved_dict_list[i], mean_bars[i], error_bars[i], per_iteration_outfile_mean, index_iterations, 'Iterations', 
                                        'Number of Actives', title=per_iteration_actives_title_mean, graph_type='mean')
                else:
                    per_iteration_actives_title = 'Unique Actives Retrieved at each Iteration'
                    total_actives_title = 'Total Unique Actives Retrieved by Iteration'

                    per_iteration_outfile = output_directory + '/charts/unique_positive_retrieved_per_iteration.png'
                    total_actives_outfile = output_directory + '/charts/total_unique_positive_retrieved_per_iteration.png'

                    plot_values_with_error_bar(cum_sum_dicts[i], cum_sum_means[i], cum_sum_errors[i], total_actives_outfile, index_iterations, 'Iterations', 
                                        'Number of Actives', title=total_actives_title, graph_type='bar')

                    plot_values_with_error_bar(retrieved_dict_list[i], mean_bars[i], error_bars[i], per_iteration_outfile, index_iterations, 'Iterations', 
                                        'Number of Actives', title=per_iteration_actives_title, graph_type='bar')
            elif('price' in method_list[i]):
                if('max' in method_list[i]):
                    max_prices_title = 'Max Prices at each Iteration'
                    max_prices_outfile = output_directory + '/charts/max_prices_graph.png'
                    plot_values_with_error(retrieved_dict_list[i], mean_bars[i], error_bars[i], max_prices_outfile, index_iterations, 'Iterations', 
                                        'Cost($)', title=max_prices_title, graph_type='line')
                    plot_prices_with_milestones(retrieved_dict_list[i], all_iteration_milestones, cost_milestones, index_iterations, 
                                                output_directory+'/charts/max_prices_graph', 'Iterations', 'Price', 'Max', figsize=(16,8))
                else:
                    mean_prices_title = 'Mean Prices at each Iteration'
                    mean_prices_outfile = output_directory + '/charts/mean_prices_graph.png'
                    plot_values_with_error(retrieved_dict_list[i], mean_bars[i], error_bars[i], mean_prices_outfile, index_iterations, 'Iterations', 
                                        'Cost($)', title=mean_prices_title, graph_type='line')
                    plot_prices_with_milestones(retrieved_dict_list[i], all_iteration_milestones, cost_milestones, index_iterations, 
                                                output_directory+'/charts/mean_prices_graph', 'Iterations', 'Price', 'Mean', figsize=(16,8))


    
    ## Write summary stats to files
    os.makedirs(directory_path + 'summary/', exist_ok=True)
    os.makedirs(directory_path + 'summary/iterations/', exist_ok=True)
    os.makedirs(directory_path + 'summary/costs/', exist_ok=True)
    os.makedirs(directory_path + 'summary/time/', exist_ok=True)
    os.makedirs(directory_path + 'summary/actives/', exist_ok=True)
    os.makedirs(directory_path + 'summary/clusters/', exist_ok=True)

    ## Max values
    aid_total_actives_title_max = 'Cumulative Max Actives Retrieved by Iteration'
    all_aid_cum_sum_output_name_max = f'{directory_path}/summary/actives/all_aid_cumulative_actives_max.png'
    plot_multi_values_line(all_aid_cum_sum_dict, all_aid_cum_sum_means, all_aid_cum_sum_errors, all_aid_cum_sum_output_name_max, index_iterations, 'Iteration', 'Number of Actives', 
                               title=aid_total_actives_title_max, graph_type='max')
    #plot_values_with_error_all
    ## Mean values
    aid_total_actives_title_mean = 'Cumulative Mean Actives Retrieved by Iteration'
    all_aid_cum_sum_output_name_mean = f'{directory_path}/summary/actives/all_aid_cumulative_actives_mean.png'
    plot_multi_values_line(all_aid_cum_sum_dict, all_aid_cum_sum_means, all_aid_cum_sum_errors, all_aid_cum_sum_output_name_mean, index_iterations, 'Iteration', 'Number of Actives', 
                               title=aid_total_actives_title_mean, graph_type='mean')
    ## Mean relative values
    # aid_total_actives_title_relative_mean = 'Cumulative Mean Actives Retrieved by Iteration'
    # all_aid_cum_sum_output_name_relative_mean = f'{directory_path}/summary/actives/all_aid_cumulative_relative_actives_mean.png'
    # plot_multi_values_line(aid_relative_cum_sum_dict, aid_relative_cum_sum_means, aid_relative_cum_sum_errors, all_aid_cum_sum_output_name_relative_mean, index_iterations, 'Iteration', 'Number of Actives', 
    #                            title=aid_total_actives_title_relative_mean, graph_type='mean')

    ## Active Sampling
    aid_rename = {'AID_2417': 'AID 2417 - polypyrimidine tractbinding protein',
             'AID_881' : 'AID 881 - lipoxygenase ALOX15B',
             'AID_902' : 'AID 902 - tumor antigen p53',
             'AID_1645851' : 'AID 1645851 - IP6K1'}
    all_aid_cum_sum_output_sample_mean = f'{directory_path}/summary/actives/sample_cumulative_actives_mean.png'
    plot_multi_values_line_sample(all_aid_cum_sum_dict, all_aid_cum_sum_means, all_aid_cum_sum_errors, all_aid_cum_sum_output_sample_mean, 
                                  sampled_aid_list, 'Iteration', 'Number of Actives', aid_rename=aid_rename, title=aid_total_actives_title_mean, graph_type='mean')

    
    # Cost plotting
    cost_per_iter_mean_title = 'Mean Cost of Proposed Set per Iteration'
    cost_per_iter_mean_outfile = f'{directory_path}/summary/costs/mean_costs_per_iteration.png'
    cost_per_iter_max_title = 'Max Cost of Proposed Set per Iteration'
    cost_per_iter_max_outfile = f'{directory_path}/summary/costs/max_costs_per_iteration.png'
    ## Max
    plot_multi_values_line(cost_per_iter_max, mean_bars, error_bars, cost_per_iter_max_outfile, index_iterations, 'Iteration', 'Cost($)', title=cost_per_iter_max_title, graph_type='max')
    ## Mean
    plot_multi_values_line(cost_per_iter_mean, cost_iter_mean_bars, error_bars, cost_per_iter_mean_outfile, index_iterations,'Iteration', 'Cost($)', title=cost_per_iter_mean_title, graph_type='mean')

    ## Cost Sampling
    cost_per_iter_mean_outfile_sample = f'{directory_path}/summary/costs/sampled_mean_costs_per_iteration.png'
    plot_multi_values_line_sample(cost_per_iter_mean, cost_iter_mean_bars, error_bars, cost_per_iter_mean_outfile_sample, sampled_aid_list, 'Iteration', 'Cost($)', title=cost_per_iter_mean_title, graph_type='mean')

    # Time plotting
    time_per_iter_mean_title = 'Mean Time of Proposed Set per Iteration'
    time_per_iter_mean_outfile = f'{directory_path}/summary/time/mean_time_per_iteration.png'
    time_per_iter_max_title = 'Max Time of Proposed Set per Iteration'
    time_per_iter_max_outfile = f'{directory_path}/summary/time/max_time_per_iteration.png'
    ## Max
    plot_multi_values_line(time_per_iter_max, mean_bars, error_bars, time_per_iter_max_outfile, index_iterations, 'Iteration', 'Time (Days)', title=time_per_iter_max_title, graph_type='max')
    time_per_iter_max_outfile_sample = f'{directory_path}/summary/time/sampled_max_time_per_iteration.png'
    plot_multi_values_line_sample(time_per_iter_max, mean_bars, error_bars, time_per_iter_max_outfile_sample, sampled_aid_list, 'Iteration', 'Time (Days)', title=time_per_iter_max_title, graph_type='max')

    ## Mean
    plot_multi_values_line(time_per_iter_mean, time_iter_mean_bars, error_bars, time_per_iter_mean_outfile, index_iterations, 'Iteration', 'Time (Days)', title=time_per_iter_mean_title, graph_type='mean')
    time_per_iter_mean_outfile_sample = f'{directory_path}/summary/time/sampled_mean_time_per_iteration.png'
    plot_multi_values_line_sample(time_per_iter_mean, time_iter_mean_bars, error_bars, time_per_iter_mean_outfile_sample, sampled_aid_list, 'Iteration', 'Time (Days)', title=time_per_iter_mean_title, graph_type='mean')



    best_methods_df = pd.DataFrame.from_dict(best_methods, orient='index')
    best_methods_means_df = pd.DataFrame.from_dict(best_method_means, orient='index')
    ### Summary
    summary_most_df = add_total_values(get_summary_dataframe(best_methods_df, threshold_pct=10), all_total_actives, summary=True)
    summary_most_df.to_csv(directory_path + 'summary/actives/most_actives_methods_summary.csv', index=False)
    summary_mean_df = add_total_values(get_summary_dataframe(best_methods_means_df, threshold_pct=10), all_total_actives, summary=True)
    summary_mean_df.to_csv(directory_path + 'summary/actives/mean_actives_methods_summary.csv', index=False)
    ## Raw
    best_methods_df = add_total_values(best_methods_df, all_total_actives)
    best_methods_means_df = add_total_values(best_methods_means_df, all_total_actives)
    best_methods_df.to_csv(directory_path + 'summary/actives/most_actives_methods_raw.csv', index=True)
    best_methods_means_df.to_csv(directory_path + 'summary/actives/mean_actives_methods_raw.csv', index=True)
    #get_summary_dataframe(best_methods_means_df, threshold_pct=10).to_csv(directory_path + 'summary/mean_actives_methods_summary.csv', index=False)

    ## Iterations completed
    iter_means_df = pd.DataFrame.from_dict(best_iter_means, orient='index').sort_index()
    iter_maxes_df = pd.DataFrame.from_dict(best_iter_maxes, orient='index').sort_index()
    iter_means_df.to_csv(directory_path + 'summary/iterations/mean_iterations_per_method.csv', index=True, index_label='AID')
    iter_maxes_df.to_csv(directory_path + 'summary/iterations/max_iterations_per_method.csv', index=True, index_label='AID')

    ## Clusters
    active_clusters_df = pd.DataFrame.from_dict(all_cluster_actives, orient='index').fillna(0).sort_index(axis=1)
    active_clusters_percent_df = active_clusters_df.div(active_clusters_df.sum(axis=1), axis=0) * 100
    active_clusters_df.to_csv(directory_path + 'summary/clusters/all_active_clusters.csv', index=True)
    active_clusters_percent_df.to_csv(directory_path + 'summary/clusters/all_active_clusters_percent.csv', index=True)

    ## Mean and Max Prices per Iteration
    cost_per_iter_max_df = pd.DataFrame.from_dict(cost_per_iter_max, orient='index').sort_index()
    cost_per_iter_mean_df = pd.DataFrame.from_dict(cost_per_iter_mean, orient='index').sort_index()
    cost_per_iter_max_df.to_csv(directory_path + 'summary/costs/max_cost_per_iteration_per_method.csv', index=True, index_label='AID')
    cost_per_iter_mean_df.to_csv(directory_path + 'summary/costs/mean_cost_per_iteration_per_method.csv', index=True, index_label='AID')

    pd.DataFrame.from_dict(mean_cost_all_iters, orient='index').sort_index().to_csv(directory_path + 'summary/costs/mean_cost_all_iterations.csv', index=True, index_label='AID')
    pd.DataFrame.from_dict(max_cost_all_iters, orient='index').sort_index().to_csv(directory_path + 'summary/costs/max_cost_all_iterations.csv', index=True, index_label='AID')

    ## Mean and Max Iteration Times
    time_per_iter_max_df = pd.DataFrame.from_dict(time_per_iter_max, orient='index').sort_index()
    time_per_iter_mean_df = pd.DataFrame.from_dict(time_per_iter_mean, orient='index').sort_index()
    time_per_iter_max_df.to_csv(directory_path + 'summary/time/max_time_per_iteration_per_method.csv', index=True, index_label='AID')
    time_per_iter_mean_df.to_csv(directory_path + 'summary/time/mean_time_per_iteration_per_method.csv', index=True, index_label='AID')

    pd.DataFrame.from_dict(mean_time_all_iters, orient='index').sort_index().to_csv(directory_path + 'summary/time/mean_time_all_iterations.csv', index=True, index_label='AID')
    pd.DataFrame.from_dict(max_time_all_iters, orient='index').sort_index().to_csv(directory_path + 'summary/time/max_time_all_iterations.csv', index=True, index_label='AID')

    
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