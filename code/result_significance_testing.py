'''
USAGE:

Varied Budget:
    python result_significance_testing.py --directory D:/Gitter_Lab/discrete_bo/updated_pipeline_runs/varied_costs/ --output_dir ../significance_testing/varied_costs/

Total Budget:
    python result_significance_testing.py --directory D:/Gitter_Lab/discrete_bo/updated_pipeline_runs/total_budget/ --output_dir ../significance_testing/total_budget/

Uniform Budget:
    python result_significance_testing.py --directory D:/Gitter_Lab/discrete_bo/updated_pipeline_runs/uniform_costs/ --output_dir ../significance_testing/uniform_costs/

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
import scipy.stats as stats
from statsmodels.stats.anova import AnovaRM
from statsmodels.stats.multicomp import pairwise_tukeyhsd, MultiComparison
import statsmodels.stats.multicomp as multi
import statsmodels.formula.api as smf

warnings.simplefilter(action='ignore', category=DtypeWarning)

def sum_results(dataframe, col_name):

    if(col_name != 'time_days'):
        return sum(dataframe[col_name].values)
    else:
        return max(dataframe[col_name].values)
    
def iteration_sum_results(dataframe, col_name):
    iteration_dict = {}
    for i in range(max(dataframe['Iteration'].values)):
        subframe = dataframe[dataframe['Iteration'] == i]
        if(col_name != 'time_days'):
            iteration_dict[i] = sum(subframe[col_name].values)
        else:
            iteration_dict[i] = max(subframe[col_name].values)

    return iteration_dict

#actives_primary_row = {'AID' : AID_no, 'Seed' : random_seed, 'Method' : method_name, 'Value' : total_actives_primary / total_actives[AID_no]}
def convert_to_frame(iteration_dict, aid_no, seed, method_name, total_actives):
    ''' Convert the iteration dict into the same format for readability'''
    subframe = pd.DataFrame()
    for iteration, value in iteration_dict.items():
        row = {'AID' : aid_no, 'Seed' : seed, 'Method' : method_name, 'Iteration' : iteration ,'Value' : value / total_actives}
        subframe = pd.concat([subframe, pd.DataFrame([row])], ignore_index=True)

    return subframe

def get_values_of_results(directory, alien_directory):
    ''' Get the values of all results for significance testing '''
    all_aid_results = defaultdict()

    all_aid_actives= pd.DataFrame()
    all_aid_cost = pd.DataFrame()
    all_aid_time = pd.DataFrame()

    all_aid_actives_per = pd.DataFrame()


    total_actives = {
        'AID_1454' : 241,
        'AID_1645851' : 384,
        'AID_1671188' : 48,
        'AID_1671194' : 60,
        'AID_1745857' : 237,
        'AID_2417' : 2931,
        'AID_881' : 374,
        'AID_902' : 820
    }

    methods_list = {
        'bandit' : 'all_bandit.csv',
        'bandit_unaware' : 'all_bandit.csv',
        'greedy_activity' : 'all_greedy.csv',
        'greedy_cost' : 'all_greedy.csv',
        'knapsack' : 'all_bo_knapsack.csv',
        'random' : 'all_bo_random.csv'
    }

    for subdir in os.listdir(directory):
        if('AID' not in subdir):
            continue
        AID_no = subdir
        print('#'*60)
        print(AID_no)
        print('#' *60)

        for seed_subdir in os.listdir(os.path.join(directory, subdir)):
            if(seed_subdir == 'charts'):
                continue
            random_seed = seed_subdir.split('_')[-1]
            print(seed_subdir)
            seed_path = os.path.join(directory, subdir, seed_subdir)
            for method, file in methods_list.items():
                
                method_name = method
                secondary_method_name = method
                try:
                    results_df = pd.read_csv(os.path.join(seed_path, method, file), header=0)
                    secondary_results = pd.DataFrame()
                    if(method == 'knapsack'):
                        method_name = 'bo_knapsack'
                        secondary_results = pd.read_csv(os.path.join(seed_path, method, 'all_bo_knapsack_no_diversity.csv'), header=0)
                        secondary_method_name = 'bo_knapsack_no_div'
                    elif(method == 'random'):
                        method_name = 'bo_random'
                        secondary_results = pd.read_csv(os.path.join(seed_path, method, 'all_double_random.csv'), header=0)
                        secondary_method_name = 'double_random'

                    total_actives_primary = sum_results(results_df, 'PUBCHEM_ACTIVITY_OUTCOME')
                    total_cost_primary = sum_results(results_df, 'priceUsd')
                    total_time_primary = sum_results(results_df, 'time_days')
                    if(len(secondary_results) != 0):
                        total_actives_secondary = sum_results(secondary_results, 'PUBCHEM_ACTIVITY_OUTCOME')
                        total_cost_secondary = sum_results(secondary_results, 'priceUsd')
                        total_time_seconary = sum_results(secondary_results, 'time_days')

                    actives_primary_row = {'AID' : AID_no, 'Seed' : random_seed, 'Method' : method_name, 'Value' : total_actives_primary}
                    actives_primary_row_per = {'AID' : AID_no, 'Seed' : random_seed, 'Method' : method_name, 'Value' : total_actives_primary / total_actives[AID_no]}
                    cost_primary_row = {'AID' : AID_no, 'Seed' : random_seed, 'Method' : method_name, 'Value' : total_cost_primary}
                    time_primary_row = {'AID' : AID_no, 'Seed' : random_seed, 'Method' : method_name, 'Value' : total_time_primary }
                    if(len(secondary_results) != 0):
                        actives_secondary_row = {'AID' : AID_no, 'Seed' : random_seed, 'Method' : secondary_method_name, 'Value' : total_actives_secondary}
                        actives_secondary_row_per = {'AID' : AID_no, 'Seed' : random_seed, 'Method' : secondary_method_name, 'Value' : total_actives_secondary / total_actives[AID_no]}
                        cost_secondary_row = {'AID' : AID_no, 'Seed' : random_seed, 'Method' : secondary_method_name, 'Value' : total_cost_secondary}
                        time_seconary_row = {'AID' : AID_no, 'Seed' : random_seed, 'Method' : secondary_method_name, 'Value' : total_time_seconary}

                    all_aid_actives = pd.concat([all_aid_actives, pd.DataFrame([actives_primary_row])], ignore_index=True)
                    all_aid_actives_per = pd.concat([all_aid_actives_per, pd.DataFrame([actives_primary_row_per])], ignore_index=True)
                    all_aid_cost = pd.concat([all_aid_cost, pd.DataFrame([cost_primary_row])], ignore_index=True)
                    all_aid_time = pd.concat([all_aid_time, pd.DataFrame([time_primary_row])], ignore_index=True)
                    if(len(secondary_results) != 0):
                        all_aid_actives = pd.concat([all_aid_actives, pd.DataFrame([actives_secondary_row])], ignore_index=True)
                        all_aid_actives_per = pd.concat([all_aid_actives_per, pd.DataFrame([actives_secondary_row_per])], ignore_index=True)
                        all_aid_cost = pd.concat([all_aid_cost, pd.DataFrame([cost_secondary_row])], ignore_index=True)
                        all_aid_time = pd.concat([all_aid_time, pd.DataFrame([time_seconary_row])], ignore_index=True)
                except:
                    continue

    alien_method_name = 'ALIEN'
    for aid in os.listdir(alien_directory):
        if('AID' not in aid):
            continue
        combined_path = os.path.join(alien_directory, aid)
        for aid_seed in os.listdir(combined_path):
            seed = aid_seed.split('_')[-1]

            results_df = pd.read_csv(os.path.join(combined_path, aid_seed, 'all_molecules_selected.csv'), header=0)
            total_actives_primary = sum_results(results_df, 'PUBCHEM_ACTIVITY_OUTCOME')
            total_cost_primary = sum_results(results_df, 'priceUsd')
            total_time_primary = sum_results(results_df, 'time_days')
            actives_primary_row = {'AID' : aid, 'Seed' : seed, 'Method' : alien_method_name, 'Value' : total_actives_primary}
            actives_primary_row_per = {'AID' : aid, 'Seed' : seed, 'Method' : alien_method_name, 'Value' : total_actives_primary / total_actives[AID_no]}
            cost_primary_row = {'AID' : aid, 'Seed' : seed, 'Method' : alien_method_name, 'Value' : total_cost_primary}
            time_primary_row = {'AID' : aid, 'Seed' : seed, 'Method' : alien_method_name, 'Value' : total_time_primary }

            all_aid_actives = pd.concat([all_aid_actives, pd.DataFrame([actives_primary_row])], ignore_index=True)
            all_aid_actives_per = pd.concat([all_aid_actives, pd.DataFrame([actives_primary_row_per])], ignore_index=True)
            all_aid_cost = pd.concat([all_aid_cost, pd.DataFrame([cost_primary_row])], ignore_index=True)
            all_aid_time = pd.concat([all_aid_time, pd.DataFrame([time_primary_row])], ignore_index=True)

    
    return all_aid_actives, all_aid_actives_per, all_aid_cost, all_aid_time


def significance_testing(dataframe):
    # groups = {
    #     'bandit' : dataframe[dataframe['method'] == 'bandit'],
    #     'bandit_unaware' : dataframe[dataframe['method'] == 'bandit_unaware'],
    #     'greedy_activity' : dataframe[dataframe['method'] == 'greedy_activity'],
    #     'greedy_cost' : dataframe[dataframe['method'] == 'greedy_cost'],
    #     'knapsack' : dataframe[dataframe['method'] == 'bo_knapsack'],
    #     'knapsack_no_div' : dataframe[dataframe['method'] == 'bo_knapsack_no_div'],
    #     'bo_random' : dataframe[dataframe['method'] == 'bo_random'],
    #     'double_random' : dataframe[dataframe['method'] == 'double_random']
    # }

    results = {}
    for aid, group in dataframe.groupby('AID'):
        tukey = pairwise_tukeyhsd(endog=group['Value'], groups=group['Method'], alpha=0.05)

        results[aid] = pd.DataFrame(data=tukey._results_table.data[1:], columns=tukey._results_table.data[0])

        results[aid]['AID'] = aid 

    per_aid_results = pd.concat(results.values(), ignore_index=True)
    pair_label = per_aid_results['group1'] + ' vs ' + per_aid_results['group2']
    pivot_diff = per_aid_results.assign(pair=pair_label).pivot(
        index='pair', columns='AID', values='meandiff'
    )

    # Significance per AID (True/False)
    pivot_sig = per_aid_results.assign(pair=pair_label).pivot(
        index='pair', columns='AID', values='reject'
    )
    return pivot_diff, pivot_sig

def get_iteration_results(directory):
    ''' Get the values of all results for significance testing '''
    all_aid_actives= pd.DataFrame()
    all_aid_cost = pd.DataFrame()
    all_aid_time = pd.DataFrame()

    total_actives = {
        'AID_1454' : 241,
        'AID_1645851' : 384,
        'AID_1671188' : 48,
        'AID_1671194' : 60,
        'AID_1745857' : 237,
        'AID_2417' : 2931,
        'AID_881' : 374,
        'AID_902' : 820
    }

    methods_list = {
        'bandit' : 'all_bandit.csv',
        'bandit_unaware' : 'all_bandit.csv',
        'greedy_activity' : 'all_greedy.csv',
        'greedy_cost' : 'all_greedy.csv',
        'knapsack' : 'all_bo_knapsack.csv',
        'random' : 'all_bo_random.csv'
    }

    for subdir in os.listdir(directory):
        if('AID' not in subdir):
            continue
        AID_no = subdir
        print('#'*60)
        print(AID_no)
        print('#' *60)

        for seed_subdir in os.listdir(os.path.join(directory, subdir)):
            if(seed_subdir == 'charts'):
                continue
            random_seed = seed_subdir.split('_')[-1]
            print(seed_subdir)
            seed_path = os.path.join(directory, subdir, seed_subdir)
            for method, file in methods_list.items():
                
                method_name = method
                secondary_method_name = method
                try:
                    results_df = pd.read_csv(os.path.join(seed_path, method, file), header=0)
                    secondary_results = pd.DataFrame()
                    if(method == 'knapsack'):
                        method_name = 'bo_knapsack'
                        secondary_results = pd.read_csv(os.path.join(seed_path, method, 'all_bo_knapsack_no_diversity.csv'), header=0)
                        secondary_method_name = 'bo_knapsack_no_div'
                    elif(method == 'random'):
                        method_name = 'bo_random'
                        secondary_results = pd.read_csv(os.path.join(seed_path, method, 'all_double_random.csv'), header=0)
                        secondary_method_name = 'double_random'

                    total_actives_primary = iteration_sum_results(results_df, 'PUBCHEM_ACTIVITY_OUTCOME')
                    total_cost_primary = iteration_sum_results(results_df, 'priceUsd')
                    total_time_primary = iteration_sum_results(results_df, 'time_days')
                    if(len(secondary_results) != 0):
                        total_actives_secondary = iteration_sum_results(secondary_results, 'PUBCHEM_ACTIVITY_OUTCOME')
                        total_cost_secondary = iteration_sum_results(secondary_results, 'priceUsd')
                        total_time_seconary = iteration_sum_results(secondary_results, 'time_days')

                    all_aid_actives = pd.concat([all_aid_actives, convert_to_frame(total_actives_primary, AID_no, random_seed, method_name, total_actives[AID_no])], 
                                                ignore_index=True)
                    all_aid_cost = pd.concat([all_aid_cost, convert_to_frame(total_cost_primary, AID_no, random_seed, method_name, total_actives[AID_no])],
                                            ignore_index=True)
                    all_aid_time = pd.concat([all_aid_time, convert_to_frame(total_time_primary, AID_no, random_seed, method_name, total_actives[AID_no])], 
                                            ignore_index=True)
                    if(len(secondary_results) != 0):
                        all_aid_actives = pd.concat([all_aid_actives, convert_to_frame(total_actives_secondary, AID_no, random_seed, secondary_method_name, total_actives[AID_no])],
                                                    ignore_index=True)
                        all_aid_cost = pd.concat([all_aid_cost, convert_to_frame(total_cost_secondary, AID_no, random_seed, secondary_method_name, total_actives[AID_no])], 
                                                ignore_index=True)
                        all_aid_time = pd.concat([all_aid_time, convert_to_frame(total_time_seconary, AID_no, random_seed, secondary_method_name, total_actives[AID_no])], 
                                                ignore_index=True)
                        
                except:
                    continue


    return all_aid_actives, all_aid_cost, all_aid_time

def per_iteration_sig_testing(dataframe, output_directory):
    ''' The mixed method testing for each iteration '''
    methods = ['double_random', 'bandit', 'bandit_unaware', 'greedy_activity', 'greedy_cost', 'bo_knapsack',
                'bo_knapsack_no_div', 'bo_random']
    for iteration in range(max(dataframe['Iteration'].values)):
        subframe = dataframe[dataframe['Iteration'] == iteration]
        if(list(set(subframe['Method'].values)) == list(set(methods))):

            subframe['Method'] = pd.Categorical(subframe['Method'], 
                        categories=['double_random', 'bandit', 'bandit_unaware', 
                                    'greedy_activity', 'greedy_cost', 'bo_knapsack',
                                    'bo_knapsack_no_div', 'bo_random'])
            model_ri = smf.mixedlm('Value ~ Method', data=subframe, groups='AID')
            result_ri = model_ri.fit()

            fe_idx = result_ri.fe_params.index
            fe = pd.DataFrame({
                'Coef.': result_ri.fe_params,
                'Std.Err.': result_ri.bse_fe,
                'z': result_ri.tvalues[fe_idx],
                'p_value': result_ri.pvalues[fe_idx],
                'ci_lower': result_ri.conf_int().loc[fe_idx, 0],
                'ci_upper': result_ri.conf_int().loc[fe_idx, 1],
            })

            # Append random effects variance as a row
            re_row = pd.DataFrame({
                'Coef.': [result_ri.cov_re.iloc[0, 0]],
                'Std.Err.': [result_ri.bse_re[0] if len(result_ri.bse_re) > 0 else None],
            }, index=['AID Var'])

            summary_df = pd.concat([fe, re_row])
            summary_df.to_csv(os.path.join(output_directory, f'ri_mixed_model_iter_{iteration}.csv'), index=True)
        else:
            break

def mixed_method_testing(dataframe):
    
    dataframe['Method'] = pd.Categorical(dataframe['Method'], 
                        categories=['double_random', 'bandit', 'bandit_unaware', 
                                    'greedy_activity', 'greedy_cost', 'bo_knapsack',
                                    'bo_knapsack_no_div', 'bo_random', 'ALIEN'])
    model_ri = smf.mixedlm('Value ~ Method', data=dataframe, groups='AID')
    result_ri = model_ri.fit()

    # model_rs = smf.mixedlm('Value ~ Method', data=dataframe, groups='AID', re_formula='~Method')
    # try:
    #     result_rs = model_rs.fit()
    # except Exception as e:
    #     print(f"Random slope model failed: {e}")
    #     print("Using random intercept model only.")

    # mc = MultiComparison(dataframe['Value'], dataframe['Method'])
    # tukey_result = mc.tukeyhsd(alpha=0.05)
    fe_idx = result_ri.fe_params.index
    fe = pd.DataFrame({
        'Coef.': result_ri.fe_params,
        'Std.Err.': result_ri.bse_fe,
        'z': result_ri.tvalues[fe_idx],
        'p_value': result_ri.pvalues[fe_idx],
        'ci_lower': result_ri.conf_int().loc[fe_idx, 0],
        'ci_upper': result_ri.conf_int().loc[fe_idx, 1],
    })

    # Append random effects variance as a row
    re_row = pd.DataFrame({
        'Coef.': [result_ri.cov_re.iloc[0, 0]],
        'Std.Err.': [result_ri.bse_re[0] if len(result_ri.bse_re) > 0 else None],
    }, index=['AID Var'])

    summary_df = pd.concat([fe, re_row])
    return summary_df

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', action='store', dest='directory', required=True)
    parser.add_argument('--output_dir', type=str)
    parser.add_argument('--alien_directory', type=str, default='D:/Gitter_Lab/discrete_bo/updated_alien/')

    given_args = parser.parse_args()
    
    directory_path = given_args.directory
    output_dir = given_args.output_dir
    alien_directory = given_args.alien_directory

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'actives'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'costs'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'time'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'iterations'), exist_ok=True)
    
    aid_actives, aid_actives_per, aid_costs, aid_time = get_values_of_results(directory_path, alien_directory)
    print(aid_actives)
    ### Outputting to files
    aid_actives.to_csv(os.path.join(output_dir, 'actives', 'raw_actives.csv'), index=False)
    aid_actives_per.to_csv(os.path.join(output_dir, 'actives', 'raw_active_percent.csv'), index=False)
    aid_costs.to_csv(os.path.join(output_dir, 'costs', 'raw_costs.csv'), index=False)
    aid_time.to_csv(os.path.join(output_dir, 'time', 'raw_time.csv'), index=False)

    pivot_raw_actives, pivot_sig_actives = significance_testing(aid_actives)
    fe_active = mixed_method_testing(aid_actives)
    pivot_raw_actives.to_csv(os.path.join(output_dir, 'actives', 'tukey_pivot_values.csv'), index=True)
    pivot_sig_actives.to_csv(os.path.join(output_dir, 'actives', 'tukey_pivot_sigs.csv'), index=True)
    fe_active.to_csv(os.path.join(output_dir, 'actives', 'random_intercept_mixed_model.csv'), index=True)

    pivot_raw_actives_per, pivot_sig_actives_per = significance_testing(aid_actives_per)
    fe_active_per = mixed_method_testing(aid_actives_per)
    pivot_raw_actives_per.to_csv(os.path.join(output_dir, 'actives', 'tukey_pivot_values_percent.csv'), index=True)
    pivot_sig_actives_per.to_csv(os.path.join(output_dir, 'actives', 'tukey_pivot_sigs_percent.csv'), index=True)
    fe_active_per.to_csv(os.path.join(output_dir, 'actives', 'random_intercept_mixed_model_percent.csv'), index=True)

    pivot_raw_costs, pivot_sig_costs = significance_testing(aid_costs)
    fe_active = mixed_method_testing(aid_costs)
    pivot_raw_costs.to_csv(os.path.join(output_dir, 'costs', 'tukey_pivot_values.csv'), index=True)
    pivot_sig_costs.to_csv(os.path.join(output_dir, 'costs', 'tukey_pivot_sigs.csv'), index=True)
    fe_active.to_csv(os.path.join(output_dir, 'costs', 'random_intercept_mixed_model.csv'), index=True)

    pivot_raw_time, pivot_sig_time = significance_testing(aid_time)
    fe_active = mixed_method_testing(aid_time)
    pivot_raw_time.to_csv(os.path.join(output_dir, 'time', 'tukey_pivot_values.csv'), index=True)
    pivot_sig_time.to_csv(os.path.join(output_dir, 'time', 'tukey_pivot_sigs.csv'), index=True)
    fe_active.to_csv(os.path.join(output_dir, 'time', 'random_intercept_mixed_model.csv'), index=True)

    # ### Per-Iteration
    # print('+'*60)
    # print('Iteration Based Significance')
    # print('+'*60)
    # iter_aid_actives, iter_aid_costs, iter_aid_time = get_iteration_results(directory_path)
    # per_iteration_sig_testing(iter_aid_actives, os.path.join(output_dir, 'iterations'))

    # print('-'*50)
    # print(significance_testing(aid_actives))
    # print('+' * 50)
    # print(mixed_method_testing(aid_actives))
    # print('-'*50)
    # print(significance_testing(aid_costs))
    # print('-'*50)
    # print(significance_testing(aid_time))

