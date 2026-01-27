import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

import sys
from BatchedBO import BatchedBayesianOptimizer
from pipeline_utils import *

def scoring_function( row):
    '''Scoring function for molecules.'''
    alpha = 0.7
    beta = -0.1
    delta = 0.3
    
    activity = row['Predicted_Activity']
    diversity = row['Diversity'] if 'Diversity' in row.index else 0
    
    score = alpha * activity + delta * diversity
    return score

# def plot_by_iteration(dataframe, output_directory, iteration_col = 'Iteration'):
#     ''' Plot the KDE values by iteration'''

#     os.makedirs(output_directory, exist_ok=True)
#     score_dict = {}

#     max_iterations = max(dataframe[iteration_col].values)

#     for i in range(max_iterations):
        
#         subset_df = dataframe[dataframe[iteration_col] == i]
#         score_dict['Scoring Function Score'] = subset_df['Activity_Uncertainty'].values

#         fig, ax = plt.subplots(figsize=(10, 6))
#         for run_name, run_scores in score_dict.items():
#             sns.kdeplot(run_scores, label=run_name, ax=ax)
#         ax.set_xlabel('Score')
#         ax.set_ylabel('Density')
#         plt.title(f'Bayesian Optimization Scoring Function Distribution at Iteration: {i}')
#         ax.legend()
#         plt.savefig(output_directory + f'BO_distribution_plots_Iteration_{i}.png')

def plot_scoring_values(dataframe, output_directory, title, output_name):

    temp_score_dict = {
        'Predicted Activity': dataframe['Predicted_Activity'].values,
        'Diversity': dataframe['Diversity'].values,
        'Uncertainty': dataframe['Uncertainty'].values,
        'Scoring Function Score': dataframe['Activity_Uncertainty'].values
    }
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for run_name, run_scores in temp_score_dict.items():
        # Only plot if there's variance in the data
        if np.std(run_scores) > 1e-9:
            sns.kdeplot(run_scores, label=run_name, ax=ax, warn_singular=False)
        else:
            # Fall back to histogram for constant data
            try:
                ax.axvline(run_scores[0], label=f'{run_name} (constant)', linestyle='--')
            except:
                continue
    
    ax.set_xlabel('Score')
    ax.set_ylabel('Density')
    ax.set_title(f'{title} Scoring Values Distribution')
    ax.legend()
    
    plt.savefig(os.path.join(output_directory, f'{output_name}.png'), 
                dpi=150, bbox_inches='tight')
    plt.close() 

def plot_by_iteration_scoring_values(dataframe, output_directory, iteration_col='Iteration'):
    '''Plot the KDE values by iteration'''
    os.makedirs(output_directory, exist_ok=True)
    
    # Get unique iterations (handles any indexing scheme)
    iterations = sorted(dataframe[iteration_col].unique())
    
    for i in iterations:
        subset_df = dataframe[dataframe[iteration_col] == i]
        
        # Skip if too few samples for KDE
        if len(subset_df) < 2:
            print(f"Skipping iteration {i}: only {len(subset_df)} sample(s)")
            continue
        
        score_dict = {
            'Predicted Activity': subset_df['Predicted_Activity'].values,
            'Diversity': subset_df['Diversity'].values,
            'Uncertainty': subset_df['Uncertainty'].values,
            'Scoring Function Score': subset_df['Activity_Uncertainty'].values
        }
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        for run_name, run_scores in score_dict.items():
            # Only plot if there's variance in the data
            if np.std(run_scores) > 1e-9:
                sns.kdeplot(run_scores, label=run_name, ax=ax, warn_singular=False)
            else:
                # Fall back to histogram for constant data
                ax.axvline(run_scores[0], label=f'{run_name} (constant)', linestyle='--')
        
        ax.set_xlabel('Score')
        ax.set_ylabel('Density')
        ax.set_title(f'Bayesian Optimization Scoring Function Distribution at Iteration: {i}')
        ax.legend()
        
        plt.savefig(os.path.join(output_directory, f'BO_distribution_plots_Iteration_{i}.png'), 
                    dpi=150, bbox_inches='tight')
        plt.close(fig)  # Prevent memory leak

#C:/Users/ryank/Gitter_Lab/prototype_pipeline/discrete_bo
data_path = '../random_rf_distributions/' ## make this an argparse
random_rf = True

for file in os.listdir(data_path):
    print(file)
    directory = data_path + file + '/'
    # for file in os.listdir(directory):
    #     print(file)
    updated_directory = directory + data_path + file + '_0_knapsack/'

    aid_seed = '_'.join(file.split('_')[:2])
    try:
        bo_knapsack = pd.read_csv(directory + '/knapsack/knapsack/all_bo_knapsack.csv', header=0)
        bo_knapsack_no_div = pd.read_csv(directory + '/knapsack/knapsack/all_bo_knapsack_no_diversity.csv', header=0)
        rand_knapsack = pd.read_csv(directory + '/knapsack/knapsack/all_rand_knapsack.csv', header=0)
        rand_knapsack_no_div = pd.read_csv(directory + '/knapsack/knapsack/all_rand_knapsack_no_diversity.csv', header=0)
    except:
        bo_knapsack = pd.read_csv(updated_directory + '/knapsack/all_bo_knapsack.csv', header=0)
        bo_knapsack_no_div = pd.read_csv(updated_directory + '/knapsack/all_bo_knapsack_no_diversity.csv', header=0)
        rand_knapsack = pd.read_csv(updated_directory + '/knapsack/all_rand_knapsack.csv', header=0)
        rand_knapsack_no_div = pd.read_csv(updated_directory + '/knapsack/all_rand_knapsack_no_diversity.csv', header=0)


    print(directory)

    print('Loading BO Model')
    if(random_rf == False):
        optimizer = BatchedBayesianOptimizer.load_model(directory + '/knapsack/knapsack/optimizer.joblib')

        feature_columns = [f'pos_{i+1}' for i in range(1024)]
        rand_knapsack_rf = []
        rand_knapsack_no_div_rf = []
        for index, row in rand_knapsack.iterrows():
            rand_knapsack_rf.append(optimizer.rf.predict_proba(row[feature_columns].values.reshape(1, -1))[0][1])
        
        for index, row in rand_knapsack_no_div.iterrows():
            rand_knapsack_no_div_rf.append(optimizer.rf.predict_proba(row[feature_columns].values.reshape(1, -1))[0][1])

        rand_knapsack['Predicted_Activity'] = rand_knapsack_rf
        rand_knapsack_no_div['Predicted_Activity'] = rand_knapsack_no_div_rf



    rand_knapsack_scores = []
    rand_knapsack_no_div_scores = []
    for index, row in rand_knapsack.iterrows():
        rand_knapsack_scores.append(scoring_function(row))
    for index, row in rand_knapsack_no_div.iterrows():
        rand_knapsack_no_div_scores.append(scoring_function(row))

    ## Check on Random + knapsack (no div) -- weird bheavior

    rand_knapsack['Acquisition_Score'] = rand_knapsack_scores
    rand_knapsack_no_div['Acquisition_Score'] = rand_knapsack_no_div_scores

    rand_knapsack_actives = rand_knapsack[rand_knapsack['PUBCHEM_ACTIVITY_OUTCOME'] == 1]
    rand_knapsack_no_div_actives = rand_knapsack_no_div[rand_knapsack_no_div['PUBCHEM_ACTIVITY_OUTCOME'] == 1]

    bo_knapsack_actives = bo_knapsack[bo_knapsack['PUBCHEM_ACTIVITY_OUTCOME'] == 1]
    bo_knapsack_no_div_actives = bo_knapsack_no_div[bo_knapsack_no_div['PUBCHEM_ACTIVITY_OUTCOME'] == 1]

    print('Plotting KDEs')
    score_dict = {}
    acq_score_dict = {}
    random_score_dict = {}
    score_dict['BO + Knapsack'] = bo_knapsack['Activity_Uncertainty'].values
    score_dict['BO + Knapsack (No Diversity)'] = bo_knapsack_no_div['Activity_Uncertainty'].values
    score_dict['BO + Knapsack Actives'] = bo_knapsack_actives['Activity_Uncertainty'].values
    score_dict['BO + Knapsack (No Diversity) Actives'] = bo_knapsack_no_div_actives['Activity_Uncertainty'].values

    max_indices = [max(bo_knapsack['Iteration'].values), max(bo_knapsack_no_div['Iteration'].values)]
    os.makedirs(directory + 'by_iteration/', exist_ok=True)
    for i in range(min(max_indices)):
        try:
            temp_score_dict = {
                'BO + Knapsack': bo_knapsack[bo_knapsack['Iteration'] == i]['Activity_Uncertainty'].values,
                'BO + Knapsack (No Diversity)': bo_knapsack_no_div[bo_knapsack_no_div['Iteration'] == i]['Activity_Uncertainty'].values
                # 'BO + Knapsack Actives': bo_knapsack_actives[bo_knapsack_actives['Iteration'] == i]['Activity_Uncertainty'].values,
                # 'BO + Knapsack (No Diversity) Actives': bo_knapsack_no_div_actives[bo_knapsack_no_div_actives['Iteration'] == i]['Activity_Uncertainty'].values
            }

            cumulative_score_dict = {
                'BO + Knapsack': bo_knapsack[bo_knapsack['Iteration'] <= i]['Activity_Uncertainty'].values,
                'BO + Knapsack (No Diversity)': bo_knapsack_no_div[bo_knapsack_no_div['Iteration'] <= i]['Activity_Uncertainty'].values
                # 'BO + Knapsack Actives': bo_knapsack_actives[bo_knapsack_actives['Iteration'] == i]['Activity_Uncertainty'].values,
                # 'BO + Knapsack (No Diversity) Actives': bo_knapsack_no_div_actives[bo_knapsack_no_div_actives['Iteration'] == i]['Activity_Uncertainty'].values
            }

            fig, ax = plt.subplots(figsize=(10, 6))
            for run_name, run_scores in temp_score_dict.items():
                sns.kdeplot(run_scores, label=run_name, ax=ax)
            ax.set_xlabel('Score')
            ax.set_ylabel('Density')
            plt.title(f'Bayesian Optimization Scoring Function Distribution at Iteration {i}')
            ax.legend()
            plt.savefig(directory + f'by_iteration/BO_distribution_plots_iteration_{i}.png')
            plt.close()

            fig, ax = plt.subplots(figsize=(10, 6))
            for run_name, run_scores in cumulative_score_dict.items():
                sns.kdeplot(run_scores, label=run_name, ax=ax)
            ax.set_xlabel('Score')
            ax.set_ylabel('Density')
            plt.title(f'Bayesian Optimization Scoring Function Distribution up to Iteration {i}')
            ax.legend()
            plt.savefig(directory + f'by_iteration/BO_distribution_plots_up_to_iteration_{i}.png')
            plt.close()
        except:
            continue
        
    acq_score_dict['BO + Knapsack'] = bo_knapsack['Acquisition_Score'].values
    acq_score_dict['BO + Knapsack (No Diversity)'] = bo_knapsack_no_div['Acquisition_Score'].values
    acq_score_dict['BO + Knapsack Actives'] = bo_knapsack_actives['Acquisition_Score'].values
    acq_score_dict['BO + Knapsack (No Diversity) Actives'] = bo_knapsack_no_div_actives['Acquisition_Score'].values

    random_score_dict['Random + Knapsack'] = rand_knapsack['Acquisition_Score'].values
    random_score_dict['Random + Knapsack (No Diversity)'] = rand_knapsack_no_div['Acquisition_Score'].values
    random_score_dict['Random + Knapsack Actives'] = rand_knapsack_actives['Acquisition_Score'].values
    random_score_dict['Random + Knapsack (No Diversity) Actives'] = rand_knapsack_no_div_actives['Acquisition_Score'].values
    # For overlaid KDE plots (comparing different runs)
    fig, ax = plt.subplots(figsize=(10, 6))
    for run_name, run_scores in score_dict.items():
        sns.kdeplot(run_scores, label=run_name, ax=ax)
    ax.set_xlabel('Score')
    ax.set_ylabel('Density')
    plt.title('Bayesian Optimization Scoring Function Distribution')
    ax.legend()
    plt.savefig(directory + 'BO_distribution_plots.png')
    plt.close()
    #plt.show()

    fig, ax = plt.subplots(figsize=(10, 6))
    for run_name, run_scores in acq_score_dict.items():
        sns.kdeplot(run_scores, label=run_name, ax=ax)
    ax.set_xlabel('Score')
    ax.set_ylabel('Density')
    plt.title('Bayesian Optimization Acquisition Function Distribution')
    ax.legend()
    plt.savefig(directory + 'BO_acq_score_distribution_plots.png')
    plt.close()

    fig, ax = plt.subplots(figsize=(10, 6))
    for run_name, run_scores in random_score_dict.items():
        sns.kdeplot(run_scores, label=run_name, ax=ax)
    ax.set_xlabel('Score')
    ax.set_ylabel('Density')
    plt.title('Random Simulated Scoring Function Distribution')
    ax.legend()
    #plt.show()
    plt.savefig(directory + 'random_distribution_plots.png')
    plt.close()

    plot_by_iteration_scoring_values(bo_knapsack, directory + 'BO_knapsack_iterations/')
    plot_by_iteration_scoring_values(bo_knapsack_no_div, directory + 'BO_knapsack_no_diversity_iterations/')
    # plot_by_iteration(bo_knapsack_actives, directory + 'BO_knapsack_actives_iterations/')
    # plot_by_iteration(bo_knapsack_no_div_actives, directory + 'BO_knapsack_no_diversity_actives_iterations/')
    
    plot_scoring_values(bo_knapsack, directory, 'BO + Knapsack' ,'BO_Knapsack_scoring_values')
    plot_scoring_values(bo_knapsack_no_div, directory, 'BO + Knapsack (No Diversity)' ,'BO_Knapsack_no_div_scoring_values')
    plot_scoring_values(bo_knapsack_actives, directory, 'BO + Knapsack Actives' ,'BO_Knapsack_actives_scoring_values')
    plot_scoring_values(bo_knapsack_no_div_actives, directory, 'BO + Knapsack (No Diversity) Actives' ,'BO_Knapsack_no_div_actives_scoring_values')
    
