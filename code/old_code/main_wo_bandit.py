import numpy as np
import pandas as pd
from scipy.stats import norm
import random
from tqdm import tqdm
import os
from sklearn.cluster import KMeans
from BayesianOptimizer import BayesianOptimizer
from MultiArmedBandit import MultiArmedBandit
from pipeline_utils_wo_bandit import *
from knapsack_utils import *
import argparse
import sys
import time
import tarfile
import csv


### python main.py --filename [Filename] --output_directory [Directory] 
### Testing
### python main.py --filename ../data/price_merged.csv --output_directory ../output --num_samples 5000 --num_pos_samples 1.0 --num_clusters 10 --seed random --budget 10000 --iterations 3 --bo_points 100 --target_column Keck_Pria_AS_Retest --job_id 5 --process_id 5
if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--filename', action='store',  dest='filename', required=True)
    parser.add_argument('--output_directory', action='store', dest='outfile', required=True)
    parser.add_argument('--num_samples', action='store', dest='num_samples', required=False, default=1.0) 
    parser.add_argument('--num_pos_samples', action='store', dest='num_pos_samples', required=False, default=1.0) 
    parser.add_argument('--num_training_samples', action='store', dest='num_training_samples', required=False, default=0.1)
    parser.add_argument('--num_training_pos', action='store', dest='num_training_pos', required=False, default=0.1)
    parser.add_argument('--seed', action='store', dest='seed', required=False, default=None) 
    parser.add_argument('--fp_length', action='store', dest='fp_length', required=False, default=1024) 
    parser.add_argument('--num_clusters', action='store', dest='clusters', required=False, default=100)
    parser.add_argument('--bo_points', action='store', dest='bo_points', required=False, default=500)
    parser.add_argument('--budget', action='store', dest='budget', required=True, default=200000)
    parser.add_argument('--iterations', action='store', dest='iterations', required=True, default=25)
    parser.add_argument('--target_column', action='store', dest='target', required=True, default='Keck_Pria_AS_Retest')
    parser.add_argument('--job_id', action='store', dest='job_id', required=False, default=0)
    parser.add_argument('--process_id', action='store', dest='process_id', required=False, default=0)
    
    
    given_args = parser.parse_args()
    filename = str(given_args.filename)
    outfile = str(given_args.outfile)
    num_samples = float(given_args.num_samples)
    num_pos_samples = float(given_args.num_pos_samples)
    num_training_samples = float(given_args.num_training_samples) 
    num_training_pos = float(given_args.num_training_pos) 
    seed = given_args.seed
    fp_length = int(given_args.fp_length)
    clusters = int(given_args.clusters)
    bo_points = int(given_args.bo_points)
    total_budget = int(given_args.budget)
    iterations = int(given_args.iterations)
    target_name = str(given_args.target)
    job_id = given_args.job_id
    process_id = given_args.process_id

    code_start_time = time.perf_counter()
    '''Declaring Start Iteration -- Useful for Checkpointing'''
    start_iteration = 0

    ### Declaring this above if statement to avoid problems since these are the only ones saved in checkpointing
    all_results = pd.DataFrame()
    random_selection_set = pd.DataFrame()
    total_uncertainties = []

    ''' Divide the budget by amount per iterations '''
    budget = int(total_budget / iterations)
    leftover_budget = 0

    ''' Split the Bayesian Optimizer Points into Selected and Initiated'''
    bo_points_initialized = 10
    bo_points_selected = bo_points - bo_points_initialized

    checkpoint_dir = 'checkpoints_%s_%s/'%(str(job_id), str(process_id))
    '''Checking if this is a cold-start run or resuming from a checkpoint. '''
    if(os.path.isdir(checkpoint_dir) == False or len(os.listdir(checkpoint_dir)) == 0 ):
        ## This should make it easier to run // I don't think this solves the problem of submission I've been having
        if(os.path.isdir(checkpoint_dir) == False):
            os.makedirs(checkpoint_dir, exist_ok=False)
        if(seed != None and seed.lower() != 'random'):
            seed = int(seed)
        if(seed.lower() == 'random'):
            seed = random.randint(1, 10000000)
        ''' Write the seed to a csv file for checkpointing. '''
        temp_seed = [seed]
        pd.DataFrame(temp_seed, columns=['seed']).to_csv(checkpoint_dir + 'seed.csv', index=False)
        del temp_seed

        pos_retrieved = []

        '''Read in the filename that was passed in argument'''
        dataframe = pd.read_csv(filename, header=0)
        
        ''' Parse all the arugments through the lens of the filename'''
        if(num_samples <= 1.0):
            num_samples = int(num_samples * len(dataframe))
        else:
            num_samples = int(num_samples)
        if(num_pos_samples <= 1.0):
            num_pos_samples = int(num_pos_samples * len(dataframe[dataframe[target_name] == 1.0]))
        else:
            num_pos_samples = int(num_pos_samples)
        if(num_training_samples <= 1.0):
            num_training_samples = int(num_training_samples * len(dataframe))
        else:
            num_training_samples = int(num_training_samples)
        if(num_training_pos <= 1.0):
            num_training_pos = int(num_training_pos * len(dataframe[dataframe[target_name] == 1.0]))
        else:
            num_training_pos = int(num_training_pos)
        

        ## Initialize directory to put results in
        directory = '%s/%s_%s_%s_%s/'%(outfile, seed, num_samples, total_budget, iterations)
        os.makedirs(directory, exist_ok=True)
        print('Seed: %s'%(str(seed)))
        
        ## Get sample of dataset with all of the variables
        print('Sampling Dataset.')
        if(num_samples != len(dataframe) and num_samples > 1.0):
            sampled_price_merged = sample_known_targets(dataframe, target_name, batch_size=num_samples, 
                                                        replacement=num_pos_samples, random_seed=seed )
        elif(num_samples != len(dataframe) and num_samples <= 1.0):
            sampled_price_merged = sample_known_targets_frac(dataframe, target_name, sample_percent=num_samples, 
                                                        replacement_percent=num_pos_samples, random_seed=seed )
        elif(num_samples == len(dataframe)):
            sampled_price_merged = dataframe.sample(frac=1).reset_index(drop=True)

        ## Convert fingerprints into dataframe instead of strings and combine with sampled dataframe
        print('Converting Fingerprints to Dataframe.')
        fingerprint_df = pd.DataFrame()
        for fin in list(sampled_price_merged['Fingerprints']):
            fingerprint_df = pd.concat([fingerprint_df, string_to_dataframe_row(fin)])

        # for fin in tqdm(list(sampled_price_merged['Fingerprints'])):
        #     fingerprint_df = pd.concat([fingerprint_df, string_to_dataframe_row(fin)])
            
        fingerprint_df = fingerprint_df.apply(pd.to_numeric)
        fingerprint_df[target_name] = list(sampled_price_merged[target_name])
        fingerprint_df['priceUsd'] = list(sampled_price_merged['priceUsd'])
        fingerprint_df['SMILES'] = list(sampled_price_merged['SMILES'])
        fingerprint_df['Vendor'] = list(sampled_price_merged['Vendor'])
        fingerprint_df['Time_Days'] = list(sampled_price_merged['Time_Days'])
        fingerprint_df.reset_index(drop=True, inplace=True)

        ## Set aside a training set for initial training of random forest with set number of postives
        train_set = sample_known_targets(fingerprint_df, target_name, batch_size=num_training_samples, 
                                        replacement=num_training_pos, random_seed=seed)
        new_fingerprints = pd.concat([fingerprint_df, train_set, train_set]).drop_duplicates(keep=False)
        train_x, train_y = get_train_target(train_set, fp_length, target_name)
        ''' Save the new_fingerprints, and the training data for checkpointing'''
        new_fingerprints.to_csv(checkpoint_dir + 'new_fingerprints.csv', index=False)
        train_set.to_csv(checkpoint_dir + 'training_data.csv', index=False)

        ## Cluster the dataframe
        print('Clustering the Dataset. ')
        kmeans = KMeans(n_clusters=clusters, random_state=seed).fit(new_fingerprints[[f'pos_{i+1}' for i in range(fp_length)]].values)
        new_fingerprints['Cluster'] = kmeans.labels_

        ##  Initialize optimizer
        optimizer = BayesianOptimizer(
            candidate_df=new_fingerprints,
            feature_columns=[f'pos_{i+1}' for i in range(fp_length)],
            target_column='Activity_Uncertainty',
            true_column=target_name,
            acquisition_func='ucb',
            random_state=seed
        )
        ## Initialize the Bandit (May change to an external import to keep across runs)
        # mab = MultiArmedBandit(candidate_df=new_fingerprints,
        #               clusters = clusters,
        #               budget = budget,
        #               cluster_column='Cluster',
        #               activity_column='Activity_Uncertainty')
        
        ## Selecting Random Set for Random Confirmation
        random_selection_set = get_random_selection(fingerprint_df, iterations*bo_points, target_name, seed)
        print('Random Selection Set: ' + str(len(random_selection_set)))
        ''' Save the random selection set to a csv file for checkpointing '''
        random_selection_set.to_csv(checkpoint_dir + 'all_random_selection.csv', index=False)

        ## Train the random forest for scoring 
        print('Training Random Forest.')
        optimizer.train_rf(train_x.values, train_y)

        print('Running Optimization.')
        ''' Iterate over this optimization function '''

        total_uncertainties = []
        all_results = pd.DataFrame()

    elif(len(os.listdir(checkpoint_dir)) != 0):
        ''' Read in final_selected and all the either checkpointing files '''
        ## Read in the files that have been checkpointed
        (
            seed,
            new_fingerprints,
            train_x,
            train_y,
            all_results,
            random_selected_df,
            pos_retrieved,
            all_bo_knapsack,
            all_bo_knapsack_no_diversity,
            all_rand_knapsack,
            all_rand_knapsack_no_diversity,
            all_bo_random,
            all_double_random,
        ) = read_checkpoint(checkpoint_dir, fp_length, target_name)
        ## Read in the Bayesian Optimizer
        optimizer = BayesianOptimizer.load_model(checkpoint_dir + 'optimizer.joblib')
        #mab = MultiArmedBandit.load_model(checkpoint_dir + 'mab.joblib')
        ## Make directory in case it doesn't carry over between checkpoints
        directory = '%s/%s_%s_%s_%s/'%(outfile, seed, num_samples, total_budget, iterations)
        os.makedirs(directory, exist_ok=True)
        ## Get iterations remaining
        start_iteration = max(all_results['Iteration'].values) + 1
        #iterations = iterations[iterations.index(iteration) + 1:]
        ## Get a list of uncertainties for each of the iterations that have already happened (meant for the visualizations)
        total_uncertainties = parse_checkpoint_uncertainties(optimizer.uncertainties, bo_points, iterations)

    else:
        print('Checkpoint Directory Failed to Exist. ')
        sys.exit()
    
    #all_bandit = pd.DataFrame()
    
    all_bo_knapsack = pd.DataFrame()
    all_bo_knapsack_no_diversity = pd.DataFrame()

    all_rand_knapsack = pd.DataFrame()
    all_rand_knapsack_no_diversity = pd.DataFrame()

    all_bo_random = pd.DataFrame()
    all_double_random = pd.DataFrame()



    for iter in range(start_iteration, iterations):
        '''Check for runtime at the start of every iteration so it doesn't get part way through'''
        if((time.perf_counter() - code_start_time) >= 216000):
            # tarfile.open('checkpoints_%s_%s.tar.gz'%(str(job_id), str(process_id)), 'w:gz').add('checkpoints_%s_%s.tar.gz'%(str(job_id), str(process_id)), 
            #                                                                                    arcname='your_directory')
            sys.exit(85)
            
        print('Iteration: %s' %(str(iter)))

        start_time = time.perf_counter()
        round_budget = budget + leftover_budget
        leftover_budget = 0

        ### Run optimization
        bayesian_start = time.perf_counter()
        if(iter == 0):
            results, uncertainties = optimizer.optimize(n_iter=bo_points,
                initial_samples=bo_points_initialized  # Set to None if you want to provide your own initial points
            )
        else:
            results, uncertainties = optimizer.optimize(n_iter=bo_points,
                initial_samples=None  
            )
        
        total_uncertainties.append(uncertainties[-bo_points:])
        ## Save the optimizer after each step
        optimizer.save_model(checkpoint_dir + 'optimizer.joblib')
        bayesian_end = time.perf_counter()

        ## Update the MAB with the new dataframe
        #mab.update_dataframe(results)

        ## Assign the iteration to the results column and combine with total chosen 
        results.loc[:, ['Iteration']] = iter
        ## Remove NaNs
        results.dropna(subset=['priceUsd', 'Activity_Uncertainty'], inplace=True)
        all_results = pd.concat([all_results, results])
        all_results.to_csv(checkpoint_dir + 'all_results.csv', index=False)

        ## Initialize random selection
        if(iter == iterations-1):
            sampled_random_set = random_selection_set
            sampled_random_set.loc[:, ['Iteration']] = iter
            sampled_random_set.to_csv(checkpoint_dir + 'sampled_random.csv', index=False)
        else:
            random_selection_set, sampled_random_set = get_samples(random_selection_set, samples=bo_points, seed=seed)
            sampled_random_set.loc[:, ['Iteration']] = iter
            sampled_random_set.to_csv(checkpoint_dir + 'sampled_random.csv', index=False)

        # print('Running Multi Armed Bandit. ')
        # bandit_results = mab.run_bandit(current_iteration=iter)
        # all_bandit = pd.concat([all_bandit, bandit_results])
        # all_bandit.to_csv(checkpoint_dir + 'all_bandit.csv', index=False)
        # ## Export the MAB
        # mab.save_model(checkpoint_dir + 'mab.joblib')

        print('Running Knapsacks. ')
        knapsack_start = time.perf_counter()
        ## Run Knapsack
        activity = list(results['Activity_Uncertainty'])
        diversity = list(results['Diversity'])
        costs = list(results['priceUsd'])
        
        max_value_no_diversity, selected_items_no_diversity = knapsack(activity, costs, round_budget )
        final_selected_no_diversity = results.iloc[selected_items_no_diversity]
        all_bo_knapsack_no_diversity = pd.concat([all_bo_knapsack_no_diversity, final_selected_no_diversity])
        all_bo_knapsack_no_diversity.to_csv(checkpoint_dir + 'all_bo_knapsack_no_diversity.csv', index=False)

        ## Run MultiObjective Knapsack
        max_value, selected_items, achieved_values = multi_objective_knapsack([activity, diversity], costs, round_budget)
        final_selected = results.iloc[selected_items]
        all_bo_knapsack = pd.concat([all_bo_knapsack, final_selected])
        all_bo_knapsack.to_csv(checkpoint_dir + 'all_bo_knapsack.csv', index=False)

        ## Random + Knapsack 
        rand_values = list(sampled_random_set[target_name])
        rand_diversity = get_diversity(sampled_random_set)
        sampled_random_set['Diversity'] = rand_diversity
        rand_cost = list(sampled_random_set['priceUsd'])

        rand_max_value_no_diversity, rand_selected_items_no_diversity = knapsack(rand_values, rand_cost, round_budget)
        rand_knap_selected_no_diversity = sampled_random_set.iloc[rand_selected_items_no_diversity]
        all_rand_knapsack_no_diversity = pd.concat([all_rand_knapsack_no_diversity, rand_knap_selected_no_diversity])
        all_rand_knapsack_no_diversity.to_csv(checkpoint_dir + 'all_rand_knapsack_no_diversity.csv', index=False)

        ## Run Random + MultiObjective Knapsack
        rand_max_value, rand_selected_items, rand_achieved_values = multi_objective_knapsack([rand_values, rand_diversity], rand_cost, round_budget)
        rand_knap_selected = sampled_random_set.iloc[rand_selected_items]
        all_rand_knapsack = pd.concat([all_rand_knapsack, rand_knap_selected])
        all_rand_knapsack.to_csv(checkpoint_dir + 'all_rand_knapsack.csv', index=False)

        knapsack_end = time.perf_counter()
        print('Running Randomization Baselines. ')
        ## Discrete BO + Random Optimization --- Selecting same amount as knapsack would've selected
        bo_random_optimzation_set = results.sample(n=len(final_selected), random_state=seed)
        all_bo_random = pd.concat([all_bo_random, bo_random_optimzation_set])
        all_bo_random.to_csv(checkpoint_dir + 'all_bo_random.csv', index=False)

        ## Double Random
        double_random = sampled_random_set.sample(n = len(rand_knap_selected), random_state=seed)
        all_double_random = pd.concat([all_double_random, double_random])
        all_double_random.to_csv(checkpoint_dir + 'all_double_random.csv', index=False)

        pos_retrieved.append((sum(double_random[target_name]), sum(bo_random_optimzation_set[target_name]), 
                    sum(rand_knap_selected[target_name]), sum(rand_knap_selected_no_diversity[target_name]),
                    sum(final_selected[target_name]), sum(final_selected_no_diversity[target_name]))) 
                    #sum(bandit_results[target_name])))

        with open(checkpoint_dir + "pos_retrieved.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(pos_retrieved)  # writes each sublist as one row
        
        '''Calculate the leftover budget by the max of the chosen sets from Knapsack runs '''
        leftover_budget = round_budget - max(final_selected_no_diversity['priceUsd'].sum(), final_selected['priceUsd'].sum(), rand_knap_selected_no_diversity['priceUsd'].sum(), rand_knap_selected['priceUsd'].sum())
        print('Round Budget: ' + str(round_budget))
        print('Leftover Budget: ' + str(leftover_budget))
        

        end_time = time.perf_counter()
        elapsed_time = end_time - start_time
        bayesian_elapsed = bayesian_end - bayesian_start
        knapsack_elapsed = knapsack_end - knapsack_start
        with open(checkpoint_dir + 'timer.txt', 'a+') as f:
            f.write('Iteration %s: \n' % (str(iter)))
            f.write(f'Total Iteration Elapsed Time: {elapsed_time:.6f} seconds' + '\n')
            f.write(f'Bayesian Optimizer Elapsed Time: {bayesian_elapsed:.6f} seconds' + '\n')
            f.write(f'Knapsack Elapsed Time: {knapsack_elapsed:.6f} seconds' + '\n')
            f.write('\n')

        # ''' For checkpointing testing only -- remove after finalizing'''
        # if(iter == 1):
        #     print('Checkpointing Here: ')
        #     sys.exit(85)
    
    ## Write the logs 
    plot_retrieved(directory, pos_retrieved, iterations)
    
    write_logs(directory, all_results, all_bo_knapsack, all_bo_knapsack_no_diversity ,all_double_random, all_bo_random, all_rand_knapsack, 
            all_rand_knapsack_no_diversity, total_uncertainties, num_pos_samples, iterations, target_name)


                        
