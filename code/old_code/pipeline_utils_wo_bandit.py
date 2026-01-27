import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib.pyplot as plt
import os
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
import joblib
from BayesianOptimizer import BayesianOptimizer
import csv


def read_checkpoint(checkpoint_dir, fp_length, target_name):
    ''' Read the checkpoint that was added after job finished. '''
    ## Seed
    seed = int(pd.read_csv(checkpoint_dir + 'seed.csv', header=0)['seed'].values[0])
    ## Combined Fingerprints for BO
    new_fingerprints = pd.read_csv(checkpoint_dir + 'new_fingerprints.csv', header=0)
    ## Training Data for RF
    training_data = pd.read_csv(checkpoint_dir + 'training_data.csv', header=0)
    train_x, train_y = get_train_target(training_data, fp_length, target_name)
    ## Reading in the Results
    results_df = pd.read_csv(checkpoint_dir + 'all_results.csv', header=0)
    random_selected_df = pd.read_csv(checkpoint_dir + 'all_random_selection.csv', header=0)
    sampled_random_df = pd.read_csv(checkpoint_dir + 'sampled_random.csv', header=0)
    with open(checkpoint_dir + "pos_retrieved.csv", "r", newline="") as f:
        reader = csv.reader(f)
        pos_retrieved = [row for row in reader]

    ## Checkpoint 
    #all_bandit = pd.read_csv(checkpoint_dir + 'all_bandit.csv', header=0)
    all_bo_knapsack = pd.read_csv(checkpoint_dir + 'all_bo_knapsack.csv', header=0)
    all_bo_knapsack_no_diversity = pd.read_csv(checkpoint_dir + 'all_bo_knapsack_no_diversity.csv', header=0)
    all_rand_knapsack = pd.read_csv(checkpoint_dir + 'all_rand_knapsack.csv', header=0)
    all_rand_knapsack_no_diversity = pd.read_csv(checkpoint_dir + 'all_rand_knapsack_no_diversity.csv', header=0)
    all_bo_random = pd.read_csv(checkpoint_dir + 'all_bo_random.csv', header=0)
    all_double_random = pd.read_csv(checkpoint_dir + 'all_double_random.csv', header=0)

    return seed, new_fingerprints, train_x, train_y, results_df, random_selected_df, pos_retrieved, all_bo_knapsack, all_bo_knapsack_no_diversity, all_rand_knapsack, all_rand_knapsack_no_diversity, all_bo_random, all_double_random 


def sample_known_targets(df, target_name, batch_size, replacement=1, random_seed=None):
    pos_targets = df[df[target_name] == 1]
    neg_targets = df[df[target_name] == 0]
    # This way we can get the amount of positives within our test set we want 
    sampled_df = neg_targets.sample(n=batch_size, random_state=random_seed)
    #print(sampled_df.sample(n=replacement).index)
    sampled_df.drop(sampled_df.sample(n=replacement).index, inplace=True)
    #print(sampled_df)
    pos_sample = pos_targets.sample(n=replacement, random_state=random_seed)
    sampled_df = pd.concat([sampled_df, pos_sample])
    ## Shuffle the rows so positives are not just at the bottom
    sampled_df = sampled_df.sample(frac=1).reset_index(drop=True)
    '''
    if(sum(sampled_df[target_name]) == 0):
        sampled_df.drop(sampled_df.tail(replacement).index,inplace=True)
        pos_sample = pos_targets.sample(n=replacement, random_state=random_seed)
        #print(pos_sample)
        sampled_df = pd.concat([sampled_df, pos_sample])
    '''
    return sampled_df

def sample_known_targets_frac(df, target_name, sample_percent, replacement_percent, random_seed=None):
    pos_targets = df[df[target_name] == 1]
    neg_targets = df[df[target_name] == 0]
    # This way we can get the amount of positives within our test set we want 
    sampled_df = neg_targets.sample(frac=sample_percent, random_state=random_seed)
    #print(sampled_df.sample(n=replacement).index)
    sampled_df.drop(sampled_df.sample(frac=replacement_percent).index, inplace=True)
    #print(sampled_df)
    pos_sample = pos_targets.sample(frac=replacement_percent, random_state=random_seed)
    sampled_df = pd.concat([sampled_df, pos_sample])
    ## Shuffle the rows so positives are not just at the bottom
    sampled_df = sampled_df.sample(frac=1).reset_index(drop=True)

    return sampled_df

def string_to_dataframe_row(input_string):
    # Create a DataFrame from the string characters as separate columns
    df = pd.DataFrame([list(input_string)], columns=[f'pos_{i+1}' for i in range(len(input_string))])
    return df

def get_train_target(train_df, fingerprint_length, target_name='Keck_Pria_AS_Retest'):
    # Get the fingerprint rows and target as separate dfs
    feature_columns = [f'pos_{i+1}' for i in range(fingerprint_length)]
    train_x = pd.DataFrame(train_df[feature_columns].values, columns=feature_columns)
    train_y = np.array(train_df[target_name])
    
    return train_x, train_y

def get_samples(dataframe, samples, seed):
    # Sample points and return samples and dataframe without samples
    sampled_df = dataframe.sample(n=samples, random_state=seed)
    # Remove the samples and shuffle the dataframe
    dataframe = dataframe.drop(sampled_df.index)
    dataframe = dataframe.sample(frac=1).reset_index(drop=True)

    return dataframe, sampled_df

def get_random_selection(dataframe, samples, target_name, seed):
    '''Start the random selection'''
    random_selection_set = dataframe.sample(n=samples, random_state=seed)
    random_selection_set.dropna(subset=['priceUsd', target_name], inplace=True)
    if(len(random_selection_set) != samples):
        while(len(random_selection_set) != samples):
            new_samples_needed = samples - len(random_selection_set)
            temp_selection = dataframe.sample(n=new_samples_needed, random_state=seed)
            temp_selection.dropna(subset=['priceUsd', target_name], inplace=True)
            random_selection_set = pd.concat([random_selection_set, temp_selection])
            
        return random_selection_set
    else:
        return random_selection_set

def get_diversity(dataframe):
    '''Get the diversity metrics for random selection set. '''
    fpgen = AllChem.GetRDKitFPGenerator(fpSize=1024)
    mols = [Chem.MolFromSmiles(smi) for smi in dataframe['SMILES'].values]
    fps = [fpgen.GetFingerprint(mol) for mol in mols]
    diversities = []
    for i in range(len(fps)):
        temp_diversity = []
        for j in range(len(fps)):
            if(i != j):
                temp_diversity.append(1 - DataStructs.TanimotoSimilarity(fps[i], fps[j]))
        diversities.append(np.average(temp_diversity)) ## 1 - sim for diversity
        
    return diversities

def plot_retrieved(directory, pos_retrieved, iterations):
    ## Convert all to int as the checkpointing function converts it to string
    pos_retrieved = [list(map(int, x)) for x in pos_retrieved]
    
    pos_retrieved_double_rand = [x for x,_,_,_,_,_ in pos_retrieved]
    pos_retrieved_bo_rand = [x for _,x,_,_,_,_ in pos_retrieved]
    pos_retrieved_rand_knap = [x for _,_,x,_,_,_ in pos_retrieved]
    pos_retrieved_rand_knap_no_div = [x for _,_,_,x,_,_ in pos_retrieved]
    pos_retrieved_optim = [x for _,_,_,_,x,_ in pos_retrieved]
    pos_retrieved_optim_no_div = [x for _,_,_,_,_,x in pos_retrieved]
    #pos_retrieved_bandit = [x for _,_,_,_,_,_,x in pos_retrieved]


    data = {'Random + Random': pos_retrieved_double_rand, 'BO + Random': pos_retrieved_bo_rand,
        'Random + Knapsack': pos_retrieved_rand_knap, 'Random + Knapsack (No Diversity)': pos_retrieved_rand_knap_no_div,
            'BO + Knapsack': pos_retrieved_optim, 'BO + Knapsack (No Diversity)': pos_retrieved_optim_no_div}
            #'BO + Bandit': pos_retrieved_bandit}
    index_iterations = [str(i) for i in range(iterations)]
    plotting_df = pd.DataFrame(data, columns=list(data.keys()), index=index_iterations)
    plotting_df.plot.barh()
    plt.ylabel('Iterations')
    plt.xlabel('Number of Actives Retrieved')
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    plt.tight_layout()
    plt.savefig(directory + 'positive_retrieved_per_iteration.png')
    plt.close()

def parse_checkpoint_uncertainties(uncertainties, bo_points, iteration):
    ''' Get a list of uncertainties from the checkpoints based on the iterations '''
    total_uncertainties = []
    for i in range(iteration):
        total_uncertainties.append(uncertainties[:bo_points])
        del uncertainties[:bo_points]
    
    return total_uncertainties


def get_iteration_uncertainties(total_uncertainties, total_results, iterations):
    ''' Take the total uncertainties/chosen points and retrieve the mean and max values for each iteration '''
    mean_uncertainties = []
    max_uncertainties = []
    for i in range(len(total_uncertainties)):

        mean_uncertainties.append(sum(total_uncertainties[i])/ len(total_uncertainties[i]))
        max_uncertainties.append(max(total_uncertainties[i]))
    
    mean_activities = []
    max_activities = []
    for i in range(iterations):
        mean_activities.append(total_results[total_results['Iteration'] == i]['Activity_Uncertainty'].mean())
        max_activities.append(total_results[total_results['Iteration'] == i]['Activity_Uncertainty'].max())

    return mean_uncertainties, max_uncertainties, mean_activities, max_activities

def get_iteration_prices(results, iterations):
    ''' Get the pricing information for each of the results per iteration'''
    mean_prices = []
    max_prices = []
    for i in range(iterations):
        mean_prices.append(results[results['Iteration'] == i]['priceUsd'].mean())
        max_prices.append(results[results['Iteration'] == i]['priceUsd'].max())

    return mean_prices, max_prices

def plot_prices(directory, final_selected, final_selected_no_diversity, double_rand, bo_rand, rand_knap, 
               rand_knap_no_diversity, iterations):
    ''' Plot the pricing data for each of the results '''
    new_dir = directory + 'price_charts/'
    os.makedirs(new_dir, exist_ok=True)
    #print(final_selected)

    mean_prices_selected, max_prices_selected = get_iteration_prices(final_selected, iterations)
    mean_prices_selected_no_diversity, max_prices_selected_no_diversity = get_iteration_prices(final_selected_no_diversity, iterations)
    #mean_prices_selected_bandit, max_prices_selected_bandit = get_iteration_prices(bandit_results, iterations)
    mean_prices_selected_double_rand, max_prices_selected_double_rand = get_iteration_prices(double_rand, iterations)
    mean_prices_selected_bo_rand, max_prices_selected_bo_rand = get_iteration_prices(bo_rand, iterations)
    mean_prices_selected_rand_knap, max_prices_selected_rand_knap = get_iteration_prices(rand_knap, iterations)
    mean_prices_selected_rand_knap_no_diversity, max_prices_selected_rand_knap_no_diversity = get_iteration_prices(rand_knap_no_diversity, iterations)


    ### Plotting Mean Prices
    plt.plot(mean_prices_selected, label='BO + Multi-Knapsack')
    plt.plot(mean_prices_selected_no_diversity, label='BO + Knapsack (No Diversity)')
    plt.plot(mean_prices_selected_double_rand, label='Double Random')
    plt.plot(mean_prices_selected_bo_rand, label='Bo + Random')
    plt.plot(mean_prices_selected_rand_knap, label='Random + Multi-Knapsack')
    plt.plot(mean_prices_selected_rand_knap_no_diversity, label='Random + Knapsack (No Diversity)')
    #plt.plot(mean_prices_selected_bandit, label='BO + Bandit')
    plt.title('Mean Prices at Each Iteration')
    plt.xlabel('Iteration')
    plt.ylabel('Prices')
    plt.legend()
    plt.savefig(new_dir + 'mean_prices_graph.png')
    plt.close()

    ### Plotting Max Prices
    plt.plot(max_prices_selected, label='BO + Multi-Knapsack')
    plt.plot(max_prices_selected_no_diversity, label='BO + Knapsack (No Diversity)')
    plt.plot(max_prices_selected_double_rand, label='Double Random')
    plt.plot(max_prices_selected_bo_rand, label='Bo + Random')
    plt.plot(max_prices_selected_rand_knap, label='Random + Multi-Knapsack')
    plt.plot(max_prices_selected_rand_knap_no_diversity, label='Random + Knapsack (No Diversity)')
    #plt.plot(max_prices_selected_bandit, label='BO + Bandit')
    plt.title('Max Prices at Each Iteration')
    plt.xlabel('Iteration')
    plt.ylabel('Prices')
    plt.legend()
    plt.savefig(new_dir + 'max_prices_graph.png')
    plt.close()
   

def write_logs(directory, results, final_selected, final_selected_no_diversity,  double_rand, bo_rand, rand_knap, 
               rand_knap_no_diversity, uncertainties, num_pos_samples, iterations, target_name):
    ''' Write the logs for the run to a series of files '''
    ## Write results to a csv file
    results.to_csv(directory + 'bo_selected_points.csv', index=False)
    final_selected.to_csv(directory + 'bo_knapsack_selected_points.csv', index=False)
    final_selected_no_diversity.to_csv(directory + 'bo_knapsack_selected_points_no_diversity.csv', index=False)
    double_rand.to_csv(directory + 'double_random_points.csv', index=False)
    bo_rand.to_csv(directory + 'bo_rand_selected_points.csv', index=False)
    rand_knap.to_csv(directory + 'random_knapsack_points.csv', index=False)
    rand_knap_no_diversity.to_csv(directory + 'random_knapsack_points_no_diversity.csv', index=False)
    #bandit_results.to_csv(directory + 'bo_bandit_selected_points.csv', index=False)

    ## Plot the prices
    plot_prices(directory, final_selected, final_selected_no_diversity, double_rand, bo_rand, rand_knap, rand_knap_no_diversity, iterations)

    ## Write the plot to a png
    mean_uncertainties, max_uncertainties, mean_activities, max_activities = get_iteration_uncertainties(uncertainties, results, iterations)

    ### Plotting Mean Uncertainties/Activities
    plt.plot(mean_uncertainties, label='Uncertainty')
    plt.plot(mean_activities, label='Activity')
    plt.title('Mean Uncertainty/Activity at Each Iteration')
    plt.xlabel('Iteration')
    plt.ylabel('Uncertainty/Activity')
    plt.legend()
    plt.savefig(directory + 'mean_activity_uncertainty_graph.png')
    #plt.show()
    plt.close()
    ### Plotting Max Uncertainties/Activities
    plt.plot(max_uncertainties, label='Uncertainty')
    plt.plot(max_activities, label='Activity')
    plt.title('Mean Uncertainty/Activity at Each Iteration')
    plt.xlabel('Iteration')
    plt.ylabel('Uncertainty/Activity')
    plt.legend()
    plt.savefig(directory + 'max_activity_uncertainty_graph.png')
    #plt.show()
    plt.close()
    
    ### Write various stats to a log
    with open(directory + 'bo_run_log.txt', 'w+') as file:
        file.write('Double Random \n')
        file.write('Amount of Positives Recovered from Double Random: %s (%s / %s) \n'%(str(sum(double_rand[target_name])), 
                                                                str(sum(double_rand[target_name])), str(num_pos_samples)))
        file.write('Average Price of Double Random Selected Compounds: $%0.2f \n'%(double_rand['priceUsd'].mean()))
        file.write('Max Price of Double Random Selected Compounds: $%0.2f \n' %(double_rand['priceUsd'].max()))
        
        file.write('\n')
        
        file.write('Discrete Bayesian Optimization + Random Selection \n')
        file.write('Amount of Positives Recovered from BO + Random: %s (%s / %s) \n'%(str(sum(bo_rand[target_name])), 
                                                                str(sum(bo_rand[target_name])), str(num_pos_samples)))
        file.write('Average Price of BO + Random Selected Compounds: $%0.2f \n'%(bo_rand['priceUsd'].mean()))
        file.write('Max Price of BO + Random Selected Compounds: $%0.2f \n' %(bo_rand['priceUsd'].max()))
        
        file.write('\n')
        
        file.write('Random Selection + Knapsack Optimization \n')
        file.write('Amount of Positives Recovered from Random + Knapsack: %s (%s / %s) \n'%(str(sum(rand_knap[target_name])), 
                                                                str(sum(rand_knap[target_name])), str(num_pos_samples)))
        file.write('Average Price of Random + Knapsack Selected Compounds: $%0.2f \n'%(rand_knap['priceUsd'].mean()))
        file.write('Max Price of Random + Knapsack Selected Compounds: $%0.2f \n' %(rand_knap['priceUsd'].max()))
        file.write('Average Diversity of Compounds Selected: %0.2f \n' %(rand_knap['Diversity'].mean()))
        file.write('\n')
        file.write('Random Selection + Knapsack Optimization without Molecular Diversity \n')
        file.write('Amount of Positives Recovered from Random + Knapsack: %s (%s / %s) \n'%(str(sum(rand_knap_no_diversity[target_name])), 
                                                                str(sum(rand_knap_no_diversity[target_name])), str(num_pos_samples)))
        file.write('Average Price of Random + Knapsack Selected Compounds: $%0.2f \n'%(rand_knap_no_diversity['priceUsd'].mean()))
        file.write('Max Price of Random + Knapsack Selected Compounds: $%0.2f \n' %(rand_knap_no_diversity['priceUsd'].max()))
        
        # file.write('\n')

        # file.write('Discrete Bayesian Optimziation + Multi-Armed Bandit \n')
        # file.write('Amount of Positives Recovered from Bandit: %s (%s / %s) \n'%(str(sum(bandit_results[target_name])), 
        #                                                         str(sum(bandit_results[target_name])), str(num_pos_samples)))
        # file.write('Average Price of Bandit Selected Compounds: $%0.2f \n'%(bandit_results['priceUsd'].mean()))
        # file.write('Max Price of Bandit Selected Compounds: $%0.2f \n' %(bandit_results['priceUsd'].max()))
        # file.write('Average Diversity of Bandit Selected Compounds: %0.2f \n'%(bandit_results['Diversity'].mean()))
        # file.write('Average Activity of Bandit Selected Compounds: %s \n'%(str(bandit_results['Activity_Uncertainty'].mean())))
        # file.write('Max Activity of Bandit Selected Compounds: %s \n'%(str(bandit_results['Activity_Uncertainty'].max())))

        
        file.write('\n')
        
        file.write('Discrete Bayesian Optimization + Knapsack \n')
        file.write('Amount of Positives Recovered from BO: %s (%s / %s) \n'%(str(sum(results[target_name])), 
                                                                str(sum(results[target_name])), str(num_pos_samples)))
        file.write('Amount of Positives Recovered from Optimization: %s (%s / %s) \n'%(str(sum(final_selected[target_name])), 
                                                                str(sum(final_selected[target_name])), str(num_pos_samples)))
        file.write('Average Price of BO Selected Compounds: $%0.2f \n'%(results['priceUsd'].mean()))
        file.write('Max Price of BO Selected Compounds: $%0.2f \n' %(results['priceUsd'].max()))
        file.write('Average Diversity of BO Selected Compounds: %0.2f \n'%(results['Diversity'].mean()))
        file.write('Average Price of Final Selected Compounds: $%0.2f \n'%(final_selected['priceUsd'].mean()))
        file.write('Max Price of Final Selected Compounds: $%0.2f \n' %(final_selected['priceUsd'].max()))
        file.write('Average Diversity of Final Selected Compounds: %0.2f \n'%(final_selected['Diversity'].mean()))
        file.write('Average Activity of BO Selected Compounds: %s \n'%(str(results['Activity_Uncertainty'].mean())))
        file.write('Max Activity of BO Selected Compounds: %s \n'%(str(results['Activity_Uncertainty'].max())))
        file.write('Average Activity of Final Selected Compounds: %s \n'%(str(final_selected['Activity_Uncertainty'].mean())))
        file.write('Max Activity of Final Selected Compounds: %s \n'%(str(final_selected['Activity_Uncertainty'].max())))
        file.write('\n')
        file.write('Discrete Bayesian Optimization + Knapsack without Molecular Diversity \n')
        file.write('Amount of Positives Recovered from Optimization: %s (%s / %s) \n'%(str(sum(final_selected_no_diversity[target_name])), 
                                                                str(sum(final_selected_no_diversity[target_name])), str(num_pos_samples)))
        file.write('Average Price of Final Selected Compounds: $%0.2f \n'%(final_selected_no_diversity['priceUsd'].mean()))
        file.write('Max Price of Final Selected Compounds: $%0.2f \n' %(final_selected_no_diversity['priceUsd'].max()))
        file.write('Average Diversity of Final Selected Compounds: %0.2f \n'%(final_selected_no_diversity['Diversity'].mean()))
        file.write('Average Activity of Final Selected Compounds: %s \n'%(str(final_selected_no_diversity['Activity_Uncertainty'].mean())))
        file.write('Max Activity of Final Selected Compounds: %s \n'%(str(final_selected_no_diversity['Activity_Uncertainty'].max())))
        

     
