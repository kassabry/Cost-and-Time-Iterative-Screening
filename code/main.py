import numpy as np
import pandas as pd
from scipy.stats import norm
import random
from tqdm import tqdm
import os
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
# from BayesianOptimizer import BayesianOptimizer
# from SAASBO import BayesianOptimizer
# from OptimalSAASBO import OptimalBayesianOptimizer
#from FastBO import FastBayesianOptimizer
from BatchedBO import BatchedBayesianOptimizer
# from SparseBO import SparseBayesianOptimizer
# from SlidingBO import SlidingWindowOptimizer
from MultiArmedBandit import MultiArmedBandit
from pipeline_utils import *
from knapsack_utils import knapsack, multi_objective_knapsack
import torch
import argparse
import sys
import time
import tarfile
import csv


### python main.py --filename [Filename] --output_directory [Directory] 
### Testing
### python main.py --filename ../data/price_merged.csv --output_directory ../output --num_samples 5000 --num_pos_samples 1.0 --num_clusters 10 --seed random --budget 10000 --iterations 2 --bo_points 100 --target_column Keck_Pria_AS_Retest --job_id 5 --process_id 5 --stage2 random
if __name__ == '__main__':

    ''' ################# CONFIGURATION AND DATA PREPARATION ####################'''

    parser = argparse.ArgumentParser()
    parser.add_argument('--filename', action='store',  dest='filename', required=True)
    parser.add_argument('--output_directory', action='store', dest='outfile', required=True)
    parser.add_argument('--num_samples', action='store', dest='num_samples', required=False, default=1.0) 
    parser.add_argument('--num_pos_samples', action='store', dest='num_pos_samples', required=False, default=1.0) 
    parser.add_argument('--num_training_samples', action='store', dest='num_training_samples', required=False, default=0.05)
    parser.add_argument('--num_training_pos', action='store', dest='num_training_pos', required=False, default=0.05)
    parser.add_argument('--seed', action='store', dest='seed', required=False, default=None) 
    parser.add_argument('--fp_length', action='store', dest='fp_length', required=False, default=1024) 
    parser.add_argument('--smiles_column', action='store', dest='smiles_column', required=False, default='SMILES') 
    parser.add_argument('--num_clusters', action='store', dest='clusters', required=False, default=100)
    parser.add_argument('--bo_points', action='store', dest='bo_points', required=False, default=500)
    parser.add_argument('--budget', action='store', dest='budget', required=True, default=200000)
    parser.add_argument('--iterations', action='store', dest='iterations', required=False, default=25)
    parser.add_argument('--target_column', action='store', dest='target', required=True, default='Keck_Pria_AS_Retest')
    parser.add_argument('--job_id', action='store', dest='job_id', required=False, default=0)
    parser.add_argument('--process_id', action='store', dest='process_id', required=False, default=0)
    parser.add_argument('--stage2', action='store', dest='stage2', required=True, default='bandit')
    parser.add_argument('--training_data', action='store', dest='training_data', required=False, default='None')
    parser.add_argument('--diversity_data', action='store', dest='diversity_data', required=False, default=False)
    parser.add_argument('--checkpoint_dir', action='store', dest='checkpoint', required=True)
    parser.add_argument('--budget_aware', action='store', dest='budget_aware', required=False, default='True')
    parser.add_argument('--end_iteration', action='store', dest='end_iteration', required=False, default=50)
    parser.add_argument('--pruning', action='store', dest='pruning', required=False, default='False')
    parser.add_argument('--pruning_amount', action='store', dest='pruning_amount', required=False, default=10000)
    parser.add_argument('--random_oversample', action='store', dest='random_oversample', required=False, default=250)
    parser.add_argument('--oversample', action='store', dest='oversample', required=False, default=500)

    parser.add_argument('--plate_size', action='store', dest='plate_size', required=False, default=80)
    parser.add_argument('--fixed_cost', action='store', dest='fixed_cost', required=False, default=250) ## Based on initial tyk-2 well estimates
    
    
    given_args = parser.parse_args()
    filename = str(given_args.filename)
    outfile = str(given_args.outfile)
    checkpoint = str(given_args.checkpoint)

    num_samples = float(given_args.num_samples)
    num_pos_samples = float(given_args.num_pos_samples)
    num_training_samples = float(given_args.num_training_samples) 
    num_training_pos = float(given_args.num_training_pos) 
    seed = given_args.seed
    fp_length = int(given_args.fp_length)
    smiles_column = given_args.smiles_column
    clusters = int(given_args.clusters)
    bo_points = int(given_args.bo_points)
    iterations = int(given_args.iterations)
    target_name = str(given_args.target)
    job_id = given_args.job_id
    process_id = given_args.process_id

    if(given_args.budget.lower() != 'none'):
        total_budget = int(given_args.budget)
    else:
        ## Just some comically large number so I don't have to rework the while loop logic
        #total_budget = 100000000000000000000000000
        total_budget = 100000

    budget_aware = str_to_bool(given_args.budget_aware)
    end_iteration = int(given_args.end_iteration)

    stage2 = given_args.stage2
    plate_size = int(given_args.plate_size)
    fixed_cost = int(given_args.fixed_cost)

    if(given_args.training_data != 'None'):
        training_data = pd.read_csv(given_args.training_data, header=0) ## This is where the FDA training set would go
    else:
        training_data = given_args.training_data

    training_fp = pd.DataFrame()

    if(type(given_args.diversity_data) == bool):
        diversity_data = given_args.diversity_data
    else:
        diversity_data = pd.read_csv(given_args.diversity_data, header=0)

    diversity_simulation_percent = 0.2
    diversity_simulation_cost = 3 ## based on tyk-2 per-well esimates
    diversity_smiles_colum = 'SMILES'

    optimizer_initialization_points = 100
    optimizer_pruning = str_to_bool(given_args.pruning)
    optimizer_pruning_amount = int(given_args.pruning_amount)
    
    oversample_amount = int(given_args.oversample)
    
    random_oversample = int(given_args.random_oversample)
    random_rf = RandomForestClassifier(n_estimators=8000, max_features='log2', min_samples_leaf=1, class_weight='balanced', n_jobs=-1)


    ''' Fix this later to be the minimum of the cost dataframe'''
    minimum_cost = diversity_simulation_cost

    code_start_time = time.perf_counter()
    '''Declaring Start Iteration -- Useful for Checkpointing'''
    start_iteration = 0
    current_iteration = 0

    ### Declaring this above if statement to avoid problems since these are the only ones saved in checkpointing
    all_results = pd.DataFrame()
    all_sampled_random = pd.DataFrame()
    total_uncertainties = []

    ''' Initialize the cost of the screening '''
    total_cost = 0
    last_iteration_time = 0

    ''' Split the Bayesian Optimizer Points into Selected and Initiated'''
    bo_points_initialized = 10
    bo_points_selected = bo_points - bo_points_initialized

    #checkpoint_dir = 'checkpoints_%s_%s/'%(seed, process_id)
    checkpoint_dir = checkpoint
    '''Checking if this is a cold-start run or resuming from a checkpoint. '''
    if(os.path.isdir(checkpoint_dir) == False or len(os.listdir(checkpoint_dir)) == 0 ):
        ## This should make it easier to run // I don't think this solves the problem of submission I've been having
        if(os.path.isdir(checkpoint_dir) == False):
            os.makedirs(checkpoint_dir, exist_ok=False)
        if(seed != None and str(seed).lower() != 'random'):
            seed = int(seed)
        if(str(seed).lower() == 'random'):
            seed = random.randint(1, 10000000)
        ''' Write the seed to a csv file for checkpointing. '''
        temp_seed = [seed]
        pd.DataFrame(temp_seed, columns=['seed']).to_csv(checkpoint_dir + 'seed.csv', index=False)
        del temp_seed

        pos_retrieved = []

        '''Read in the filename that was passed in argument'''
        dataframe = pd.read_csv(filename, header=0)
        
        ''' Parse all the arugments through the lens of the filename'''
        if(given_args.training_data == 'None'):
            if(num_training_samples <= 1.0):
                num_training_samples = int(num_training_samples * len(dataframe))
            else:
                num_training_samples = int(num_training_samples)
            if(num_training_pos <= 1.0):
                num_training_pos = int(num_training_pos * len(dataframe[dataframe[target_name] == 1.0]))
            else:
                num_training_pos = int(num_training_pos)

        if(num_samples <= 1.0):
            num_samples = int(num_samples * len(dataframe))
        else:
            num_samples = int(num_samples)
        if(num_pos_samples <= 1.0):
            num_pos_samples = int(num_pos_samples * len(dataframe[dataframe[target_name] == 1.0]))
        else:
            num_pos_samples = int(num_pos_samples)

        

        ## Initialize directory to put results in
        #directory = '%s/%s_%s_%s_%s/'%(outfile, seed, num_samples, total_budget, iterations)
        if(budget_aware == False):
            directory = '%s_%s_unaware/'%(outfile, stage2)
            os.makedirs(directory, exist_ok=True)
        else:
            directory = '%s_%s/'%(outfile, stage2)
            os.makedirs(directory, exist_ok=True)

        if(stage2 == 'random'):
            os.makedirs(directory + '/random/', exist_ok=True)
        elif(stage2 == 'knapsack'):
            os.makedirs(directory + '/knapsack/', exist_ok=True)
        elif(stage2 == 'bandit'):
            os.makedirs(directory + '/bandit/', exist_ok=True)
        elif(stage2 == 'greedy_cost'):
            os.makedirs(directory + '/greedy_cost/', exist_ok=True)
        elif(stage2 == 'greedy_activity'):
            os.makedirs(directory + '/greedy_activity/', exist_ok=True)
        print('Seed: %s'%(str(seed)))
        
        ## Get sample of dataset with all of the variables
        fingerprint_df = pd.DataFrame()
        print('Sampling Dataset.')
        if(num_samples != len(dataframe) and num_samples > 1.0):
            # print(len(dataframe)), print(num_pos_samples), print(len(dataframe[dataframe[target_name] == 1.0]))
            sampled_price_merged = sample_known_targets(dataframe, target_name, batch_size=num_samples, 
                                                        replacement=num_pos_samples, random_seed=seed )
        elif(num_samples != len(dataframe) and num_samples <= 1.0):
            sampled_price_merged = sample_known_targets_frac(dataframe, target_name, sample_percent=num_samples, 
                                                        replacement_percent=num_pos_samples, random_seed=seed )
        elif(num_samples == len(dataframe)):
            sampled_price_merged = dataframe.sample(frac=1, random_state=seed).reset_index(drop=True)

    
        ## Convert fingerprints into dataframe instead of strings and combine with sampled dataframe
        print('Converting Fingerprints to Dataframe.')
        fingerprint_time = time.time()
        
        if('Fingerprints' in sampled_price_merged.columns):
            for fin in list(sampled_price_merged['Fingerprints']):
                fingerprint_df = pd.concat([fingerprint_df, string_to_dataframe_row(fin)])
        else:
            for fp in smiles_to_fp(sampled_price_merged, smiles_column, fp_length):
                fingerprint_df = pd.concat([fingerprint_df, string_to_dataframe_row(fp)])
            # for fp in tqdm(smiles_to_fp(sampled_price_merged, smiles_column, fp_length)):
            #     fingerprint_df = pd.concat([fingerprint_df, string_to_dataframe_row(fp)])
        
        
        print('Fingerprting converting time: %s'%(time.time() - fingerprint_time))
        # for fin in tqdm(list(sampled_price_merged['Fingerprints'])):
        #     fingerprint_df = pd.concat([fingerprint_df, string_to_dataframe_row(fin)])
            
        fingerprint_df = fingerprint_df.apply(pd.to_numeric)
        fingerprint_df[target_name] = sampled_price_merged[target_name].values
        fingerprint_df['priceUsd'] = sampled_price_merged['priceUsd'].values
        fingerprint_df[smiles_column] = sampled_price_merged[smiles_column].values
        fingerprint_df['vendor'] = sampled_price_merged['vendor'].values
        fingerprint_df['time_days'] = sampled_price_merged['time_days'].values
        fingerprint_df.reset_index(drop=True, inplace=True)

        if(given_args.training_data == 'None'):

            ## Set aside a training set for initial training of random forest with set number of postives
            training_fp = sample_known_targets(fingerprint_df, target_name, batch_size=num_training_samples, 
                                            replacement=num_training_pos, random_seed=seed)
            train_x, train_y = get_train_target(training_fp, fp_length, target_name)
            # new_fingerprints = pd.concat([fingerprint_df, training_fp, training_fp]).drop_duplicates(keep=False)
            new_fingerprints = fingerprint_df.drop(training_fp.index).reset_index(drop=True)
            optimizer_initialization_fps = training_fp.sample(frac=1).reset_index(drop=True)
            optimizer_initialization_fps.to_csv(checkpoint_dir + 'optimizer_initialization_data.csv', index=False)
            training_fp.to_csv(checkpoint_dir + 'training_data.csv', index=False)
        else:
            ## Get fingerprints for the training data
            # Convert SMiles to FP
            #optimizer_initialization_data = training_data.sample(n=optimizer_initialization_points)
            ## Sample to make sure there is at least 1 active from the training data for the optimizers random forest 
            # try:
            #     ## Fix the problem regarding there being no positives in one of the training sets
            #     optimizer_initialization_data = sample_known_targets(training_data, target_name, batch_size=optimizer_initialization_points, 
            #                                     replacement=1, random_seed=seed)
            # except:
            #     ## If the training data set is less than the amount of optimizer initialzation points then just use the whole 
            #     ## training data
            #     optimizer_initialization_data = training_data.sample(frac=1).reset_index(drop=True)
            ''' I don't think there's any reason to not just select the entire training set as the optimizater intialization data -- even if they are different sizes'''
            optimizer_initialization_data = training_data.sample(frac=1).reset_index(drop=True)

            #training_data = pd.concat([training_data, optimizer_initialization_data, optimizer_initialization_data]).drop_duplicates(keep=False)
            optimizer_initialization_fps = combine_into_fp_df(optimizer_initialization_data, smiles_column, target_name, fp_length=fp_length, calc_smiles=True)
            optimizer_initialization_fps.to_csv(checkpoint_dir + 'optimizer_initialization_data.csv', index=False)

            ''' I don't think this works because it requires pricing data which I wont have for the fp reassignments --- Modify before prospective runs'''
            training_fp = combine_into_fp_df(training_data, smiles_column, target_name, fp_length=fp_length, calc_smiles=True)
            train_x, train_y = get_train_target(training_fp, fp_length, target_name)
            new_fingerprints = fingerprint_df.copy()
            training_fp.to_csv(checkpoint_dir + 'training_data.csv', index=False)

        

        if(diversity_data == False or diversity_data == None):
            ## sample diveristy
            print('Simulating the Diversity Data. ')
            new_fingerprints = sample_diversity_simulation(new_fingerprints, smiles_column, seed, diversity_simulation_percent, diversity_simulation_cost)

        else:
            print('Converting Diversity Data to Fingerprints. ')
            ''' I don't think this works because it requires pricing data which I wont have for the fp reassignments --- Modify before prospective runs'''
            diversity_data['priceUsd'] = diversity_simulation_cost
            diversity_data['vendor'] = 'In-house'
            diversity_data['time_days'] = 10
            diversity_fps = combine_into_fp_df(diversity_data, diversity_smiles_colum, target_name, fp_length=fp_length, calc_smiles=True)
            new_fingerprints = pd.concat([diversity_fps, new_fingerprints])
        
        
        ''' Save the new_fingerprints, and the training data for checkpointing'''
        new_fingerprints.to_csv(checkpoint_dir + 'new_fingerprints.csv', index=False)
        #new_fingerprints_for_random = new_fingerprints.copy() ## Making a copy so I can remove random selection sets

        ## Cluster the dataframe
        print('Clustering the Dataset. ')
        kmeans = KMeans(n_clusters=clusters, random_state=seed).fit(new_fingerprints[[f'pos_{i+1}' for i in range(fp_length)]].values)
        new_fingerprints['Cluster'] = kmeans.labels_
        ## Adding a random set to select from
        new_fingerprints_for_random = new_fingerprints.copy()

        ##  Initialize optimizer
        # optimizer = BayesianOptimizer(
        #     candidate_df=new_fingerprints,
        #     feature_columns=[f'pos_{i+1}' for i in range(fp_length)],
        #     target_column='Activity_Uncertainty',
        #     smiles_column = smiles_column,
        #     training_data = training_fp,
        #     true_column=target_name,
        #     acquisition_func='ucb',
        #     random_state=seed
        # )

        # optimizer = BayesianOptimizer(
        #     candidate_df=new_fingerprints,
        #     feature_columns=[f'pos_{i+1}' for i in range(fp_length)],
        #     target_column='Activity_Uncertainty',
        #     smiles_column=smiles_column,
        #     training_data=training_fp,
        #     true_column=target_name,
        #     acquisition_func='ucb',
        #     beta=2.0,  # UCB exploration parameter (adjust based on your needs)
        #     device='cuda' if torch.cuda.is_available() else 'cpu',  # Use GPU if available
        #     refit_interval=3,  # Refit every iteration for accuracy (or 3-5 for speed)
        #     random_state=seed
        # )

        # optimizer = SparseBayesianOptimizer(
        #     candidate_df=new_fingerprints,
        #     feature_columns=[f'pos_{i+1}' for i in range(fp_length)],
        #     target_column='Activity_Uncertainty',
        #     smiles_column=smiles_column,
        #     training_data=training_fp,
        #     initialization_data = optimizer_initialization_fps,
        #     true_column=target_name,
        #     acquisition_func='ucb',
        #     beta=2.0,
        #     device='cuda' if torch.cuda.is_available() else 'cpu',
        #     refit_interval=1,
        #     random_state=seed
        # )

        # optimizer = FastBayesianOptimizer(
        #     candidate_df=new_fingerprints,
        #     feature_columns=[f'pos_{i+1}' for i in range(fp_length)],
        #     target_column='Activity_Uncertainty',
        #     smiles_column=smiles_column,
        #     training_data=training_fp,
        #     initialization_data = optimizer_initialization_fps,
        #     true_column=target_name,
        #     acquisition_func='ucb',
        #     beta=2.0,
        #     device='cuda' if torch.cuda.is_available() else 'cpu',
        #     refit_interval=1,
        #     random_state=seed
        # )

        optimizer = BatchedBayesianOptimizer(
            candidate_df=new_fingerprints,
            feature_columns=[f'pos_{i+1}' for i in range(fp_length)],
            target_column='Activity_Uncertainty',
            smiles_column=smiles_column,
            training_data=training_fp,
            initialization_data = optimizer_initialization_fps,
            true_column=target_name,
            acquisition_func='ucb',
            pruning=optimizer_pruning,
            pruning_amount=optimizer_pruning_amount,
            oversampling_amount=oversample_amount,
            beta=2.0,
            device='cuda' if torch.cuda.is_available() else 'cpu',
            refit_interval=1,
            random_state=seed,
            chunk_size=250
        )
        ## Initialize the Bandit (May change to an external import to keep across runs)
        if(stage2 == 'bandit'):
            mab = MultiArmedBandit(candidate_df=new_fingerprints,
                        clusters = clusters,
                        budget = total_budget,
                        plate_size = plate_size, ## changed from plate_size
                        #batch_size=384, ## Added this to help the bandit can remove
                        seed = seed, 
                        cluster_column='Cluster',
                        activity_column='Activity_Uncertainty')
            
        ## Selecting Random Set for Random Confirmation
        #random_selection_set = get_random_selection(new_fingerprints, iterations*bo_points, target_name, seed)
        #print('Random Selection Set: ' + str(len(random_selection_set)))
        ''' Save the random selection set to a csv file for checkpointing '''
        new_fingerprints_for_random.to_csv(checkpoint_dir + 'all_random_selection.csv', index=False)

        ## Train the random forest for scoring 
        print('Training Random Forest.')
        optimizer.train_rf(train_x.values, train_y)
        random_rf.fit(train_x.values, train_y)

        print('Running Optimization.')
        ''' Iterate over this optimization function '''

        total_uncertainties = []
        total_iterations = []
        total_uncertainties_df = pd.DataFrame()
        all_results = pd.DataFrame()

        if(stage2 == 'bandit'):
            all_bandit = pd.DataFrame()
        elif(stage2 == 'knapsack'):
            all_bo_knapsack = pd.DataFrame()
            all_bo_knapsack_no_diversity = pd.DataFrame()

            all_rand_knapsack = pd.DataFrame()
            all_rand_knapsack_no_diversity = pd.DataFrame()
        elif(stage2 == 'random'):
            all_bo_random = pd.DataFrame()
            all_double_random = pd.DataFrame()

        elif(stage2 == 'greedy_cost' or stage2 == 'greedy_activity'):
            all_greedy = pd.DataFrame()

    elif(len(os.listdir(checkpoint_dir)) != 0):
        ''' Read in final_selected and all the either checkpointing files '''
        ## Read in the files that have been checkpointed
        if(stage2 == 'bandit'):
            (
            seed,
            total_cost,
            new_fingerprints,
            train_x,
            train_y,
            all_results,
            all_sampled_random, 
            sampled_random_df,
            pos_retrieved,
            all_bandit,
            total_uncertainties_df,
            total_uncertainties,
            total_iterations,
            ) = read_checkpoint(checkpoint_dir, fp_length, target_name, stage2)
        elif(stage2 == 'knapsack'):
            (
            seed,
            total_cost,
            new_fingerprints,
            train_x,
            train_y,
            all_results,
            all_sampled_random, 
            sampled_random_df,
            pos_retrieved,
            all_bo_knapsack,
            all_bo_knapsack_no_diversity,
            all_rand_knapsack,
            all_rand_knapsack_no_diversity,
            total_uncertainties_df,
            total_uncertainties,
            total_iterations,
            ) = read_checkpoint(checkpoint_dir, fp_length, target_name, stage2)
        elif(stage2 == 'random'):
            (
            seed,
            total_cost,
            new_fingerprints,
            train_x,
            train_y,
            all_results,
            all_sampled_random, 
            sampled_random_df,
            pos_retrieved,
            all_bo_random,
            all_double_random,
            total_uncertainties_df,
            total_uncertainties,
            total_iterations,
            ) = read_checkpoint(checkpoint_dir, fp_length, target_name, stage2)

        elif(stage2 == 'greedy_cost' or stage2 == 'greedy_activity'):
            (
            seed,
            total_cost,
            new_fingerprints,
            train_x,
            train_y,
            all_results,
            all_sampled_random, 
            sampled_random_df,
            pos_retrieved,
            all_greedy,
            total_uncertainties_df,
            total_uncertainties,
            total_iterations,
            ) = read_checkpoint(checkpoint_dir, fp_length, target_name, stage2)

        ## Read in the Bayesian Optimizer
        optimizer = BatchedBayesianOptimizer.load_model(checkpoint_dir + 'optimizer.joblib')
        if(stage2 == 'bandit'):
            mab = MultiArmedBandit.load_model(checkpoint_dir + 'mab.joblib')

        random_rf.fit(train_x, train_y)

        ## Update the random_selection_set to keep up with updated iterations
        # random_selection_set = get_random_selection(new_fingerprints, iterations*bo_points, target_name, seed)
        # random_selection_set.to_csv(checkpoint_dir + 'all_random_selection.csv', index=False)
        ## Make directory in case it doesn't carry over between checkpoints
        if(budget_aware == False):
            directory = '%s_%s_unaware/'%(outfile, stage2)
            os.makedirs(directory, exist_ok=True)
        else:
            directory = '%s_%s/'%(outfile, stage2)
            os.makedirs(directory, exist_ok=True)
        ## Get iterations remaining
        #print(os.listdir(checkpoint_dir))
        start_iteration = max(all_results['Iteration'].values) + 1
        code_start_time = time.perf_counter()
        print('Checkpointing Total Cost: %s'%(total_cost))
        ## Setting current iteration
        current_iteration = max(total_iterations) + 1
        #iterations = iterations[iterations.index(iteration) + 1:]
        ## Get a list of uncertainties for each of the iterations that have already happened (meant for the visualizations)
        #total_uncertainties = parse_checkpoint_uncertainties(optimizer.uncertainties, bo_points, iterations)

    else:
        print('Checkpoint Directory Failed to Exist. ')
        sys.exit()

    ''' Potentially make this percentage based -- so it doesn't rerun an entire screen for a single chemical'''
    while (total_cost + minimum_cost) < total_budget:
        ''' ################ STAGE 1 ############################'''
    #for iter in range(start_iteration, iterations):
        ## Adding in the fixed cost of doing a screening at the start of every run
        iteration_budget = get_iteration_cost(iteration = current_iteration)

        iteration_start_time = time.perf_counter()
        total_cost += fixed_cost
        ## Checking to see if another iteration would break the budget
        if(total_cost >= total_budget):
            print('Cannot afford another iteration with the given fixed costs')
            total_cost -= fixed_cost
            break
        ''' Reworked budget-unaware bandit to have a budget'''
        # if(budget_aware == False and current_iteration == end_iteration):
        #     break
        '''Check for runtime at the start of every iteration so it doesn't get part way through'''
        full_runtime = time.perf_counter() - code_start_time
        if((full_runtime + last_iteration_time) >= 244800):
            sys.exit(85)

        ''' Initialize the empty water mol used to fill space in an assay less than 80 '''
        water_mol = initialize_water_mol(new_fingerprints, smiles_column, target_name, current_iteration, fp_length)
        #print('water mol: %s' %(water_mol))
        print('------------------------------- \n') 
        print('Iteration: %s' %(str(current_iteration)))
        print('------------------------------- \n') 

        start_time = time.perf_counter()
        # round_budget = budget + leftover_budget
        # leftover_budget = 0

        ### Run optimization
        #if(len(iteration_results) == 0):
        bayesian_start = time.perf_counter()

        if(current_iteration == 0):
            print('Initializing the Optimizer. ')
            #print(optimizer_initialization_fps)
            optimizer.initialize_optimizer()
        # if(current_iteration == 0):
        #     results, uncertainties = optimizer.optimize(n_iter=bo_points,
        #         initial_samples=bo_points_initialized  # Set to None if you want to provide your own initial points
        #     )
        # else:
        #     results, uncertainties = optimizer.optimize(n_iter=bo_points,
        #         initial_samples=None  
        #     )
        print('Suggesting Next Batch of Molecules. ')
        # selected_global = optimizer.prefilter_candidates(n_keep = 1000)
        # print(selected_global)
        # sys.exit()
        results = optimizer.suggest_batch(n_suggestions = bo_points, diversity_weight = 0.4)
        uncertainties = results['Uncertainty'].tolist()
        print('Elapsed Time: %s'%(time.perf_counter() - bayesian_start))
        total_uncertainties.extend(uncertainties[-bo_points:])
        for i in range(len(uncertainties[-bo_points:])):
            total_iterations.append(current_iteration)
        ## Writing uncertainties to checkpoints
        #print('Lengths: %s/%s'%(len(total_uncertainties), len(total_iterations)))
        pd.DataFrame({'Uncertainties' : total_uncertainties, 'Iteration' : total_iterations}).to_csv(checkpoint_dir + 'total_uncertainties.csv', index=False)

        bayesian_end = time.perf_counter()
        #print('Results: %s'%(results))
        #results.to_csv('debugging_results.csv', index=False)
        # iteration_results = results.copy()
        #else:
        #   results = iteration_results.copy()

        ## Assign the iteration to the results column and combine with total chosen 
        results.loc[:, ['Iteration']] = current_iteration
        ## Remove NaNs
        results.dropna(subset=['priceUsd', 'Activity_Uncertainty'], inplace=True)
        all_results = pd.concat([all_results, results])
        all_results.to_csv(checkpoint_dir + 'all_results.csv', index=False)

        ## Initialize random selection
        new_fingerprints_for_random, sampled_random_set = get_samples(new_fingerprints_for_random, samples=random_oversample, seed=seed)
        sampled_random_set.dropna(subset=['priceUsd'], inplace=True)
        sampled_random_set.loc[:, ['Iteration']] = current_iteration
        sampled_random_set['Predicted_Activity'] = random_rf.predict_proba(sampled_random_set[[f'pos_{i+1}' for i in range(fp_length)]].values)[:, 1]

        sampled_random_set.to_csv(checkpoint_dir + 'sampled_random.csv', index=False)
        all_sampled_random = pd.concat([all_sampled_random, sampled_random_set])
        all_sampled_random.to_csv(checkpoint_dir + 'all_sampled_random.csv', index=False)

        ''' ################ STAGE 2 ############################'''


        if(stage2 == 'bandit'):
            print('Running Multi Armed Bandit. ')
            ## Update the MAB with the new dataframe
            #print('Pre Update Bandit 1: %s'%(mab.candidate_df))
            mab.update_dataframe(results)
            #print('Post Update Bandit 1: %s'%(mab.candidate_df))
            bandit_results = mab.run_bandit(current_iteration=current_iteration)
            print('Bandit Result Length: %s'%(len(bandit_results)))
            #print('Post Run Bandit: %s'%(mab.candidate_df))
        
            print('Refitting the Bayesian Optimizer and Update the Bandit. ')
            if(budget_aware == False):
                ## Since we do have a budget, sort by the top predicted values
                bandit_results = bandit_results.sort_values(by=['Predicted_Activity'], ascending=False)
                ## May want to rerun this and sort_values by priceUsd to get a more accurate comparison of the bandits

                bandit_results = bandit_results[:plate_size]

                ## Update after filtering down because ultimately these are the only ones chosen
                optimizer.update_with_selected_subset(selected_molecules = bandit_results)
                # optimizer.update_true_values(update_frame=bandit_results)
                # optimizer.update_rf()
                mab.update_bandit(update_frame=bandit_results, true_column=target_name)
            else:
                if(len(bandit_results) < plate_size):
                    ## Update before adding water mols to avoid errors in updates
                    ## Trim down in case it's over budget

                    temp_sorted_df = bandit_results.sort_values(by=['priceUsd'], ascending=True)
                    #mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                    mask = temp_sorted_df['priceUsd'].cumsum() <= (iteration_budget - fixed_cost) 
                    chosen = temp_sorted_df.loc[mask]
                    ## Checking that the iteration cost follows both the total budget and the iteration budget
                    if(sum(chosen['priceUsd']) + total_cost > total_budget):
                        second_mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                        chosen = temp_sorted_df.loc[second_mask]

                    bandit_results = bandit_results.loc[bandit_results.index.isin(chosen.index)]

                    #print('Bandit Results: %s'%(bandit_results['priceUsd'].cumsum()))
                    optimizer.update_with_selected_subset(selected_molecules = bandit_results)
                    # optimizer.update_true_values(update_frame=bandit_results)
                    # optimizer.update_rf()
                    #print('Pre Update Bandit 2: %s'%(mab.candidate_df))
                    mab.update_bandit(update_frame=bandit_results, true_column=target_name)
                    #print('Post Update Bandit 2: %s'%(mab.candidate_df))
                    
                    print('Adding Water Mols. ')
                    water_df = pd.concat([water_mol]*(plate_size-len(bandit_results)), ignore_index=True)
                    bandit_results = pd.concat([bandit_results, water_df])

                else:
                    ## Trim down in case it's over budget
                    #if(sum(bandit_results['priceUsd']) + total_cost > total_budget):

                    temp_sorted_df = bandit_results.sort_values('priceUsd')
                    #mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                    mask = temp_sorted_df['priceUsd'].cumsum() <= (iteration_budget - fixed_cost)
                    chosen = temp_sorted_df.loc[mask]
                    ## Checking that the iteration cost follows both the total budget and the iteration budget
                    if(sum(chosen['priceUsd']) + total_cost > total_budget):
                        second_mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                        chosen = temp_sorted_df.loc[second_mask]
                    bandit_results = bandit_results.loc[bandit_results.index.isin(chosen.index)]

                    bandit_results = bandit_results[:plate_size]
                    ## Update after filtering down because ultimately these are the only ones chosen
                    # optimizer.update_true_values(update_frame=bandit_results)
                    # optimizer.update_rf()
                    optimizer.update_with_selected_subset(selected_molecules = bandit_results)
                    mab.update_bandit(update_frame=bandit_results, true_column=target_name)

                    ## Adding water mols in case trimming down went under plate size
                    if(len(bandit_results) < plate_size):
                        print('Adding Water Mols. ')
                        water_df = pd.concat([water_mol]*(plate_size-len(bandit_results)), ignore_index=True)
                        bandit_results = pd.concat([bandit_results, water_df])

            bandit_results.reset_index(drop=True, inplace=True)
            all_bandit = pd.concat([all_bandit, bandit_results])
            all_bandit.to_csv(checkpoint_dir + 'all_bandit.csv', index=False)
            
            ## Export the MAB
            mab.save_model(checkpoint_dir + 'mab.joblib')

            total_cost += bandit_results['priceUsd'].sum()
            # leftover_budget = round_budget - bandit_results['priceUsd'].sum()
            # print('Round Budget: ' + str(round_budget))
            # print('Leftover Budget: ' + str(leftover_budget))

            pos_retrieved.append(sum(bandit_results[target_name]))

            with open(checkpoint_dir + "pos_retrieved.csv", "a+", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(pos_retrieved)  # writes each sublist as one row

        if(stage2 == 'knapsack'):
            print('Running Knapsacks. ')
            knapsack_start = time.perf_counter()
            ## Run Knapsack
            activity = list(results['Activity_Uncertainty'])
            diversity = list(results['Diversity'])
            costs = list(results['priceUsd'])
            
            #max_value_no_diversity, selected_items_no_diversity = knapsack(activity, costs, total_budget )
            max_value_no_diversity, selected_items_no_diversity = knapsack(activity, costs, (iteration_budget - fixed_cost) )
            final_selected_no_diversity = results.iloc[selected_items_no_diversity]
            ## Adding water mols
            if(len(final_selected_no_diversity) < plate_size):

                #if(sum(final_selected_no_diversity['priceUsd']) + total_cost > total_budget):
                temp_sorted_df = final_selected_no_diversity.sort_values('priceUsd')
                #mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                mask = temp_sorted_df['priceUsd'].cumsum() <= (iteration_budget - fixed_cost)
                chosen = temp_sorted_df.loc[mask]
                ## Checking that the iteration cost follows both the total budget and the iteration budget
                if(sum(chosen['priceUsd']) + total_cost > total_budget):
                    second_mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                    chosen = temp_sorted_df.loc[second_mask]

                final_selected_no_diversity = final_selected_no_diversity.loc[final_selected_no_diversity.index.isin(chosen.index)]
                    # mask = final_selected_no_diversity['priceUsd'].cumsum() <= total_budget
                    # final_selected_no_diversity = final_selected_no_diversity.loc[mask]

                water_df = pd.concat([water_mol]*(plate_size-len(final_selected_no_diversity)), ignore_index=True)
                final_selected_no_diversity = pd.concat([final_selected_no_diversity, water_df])

            else:
                ## Limiting to plate size
                final_selected_no_diversity = final_selected_no_diversity[:plate_size]
                #if(sum(final_selected_no_diversity['priceUsd']) + total_cost > total_budget):
                temp_sorted_df = final_selected_no_diversity.sort_values('priceUsd')
                #mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                mask = temp_sorted_df['priceUsd'].cumsum() <= (iteration_budget - fixed_cost)
                chosen = temp_sorted_df.loc[mask]
                ## Checking that the iteration cost follows both the total budget and the iteration budget
                if(sum(chosen['priceUsd']) + total_cost > total_budget):
                    second_mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                    chosen = temp_sorted_df.loc[second_mask]
                final_selected_no_diversity = final_selected_no_diversity.loc[final_selected_no_diversity.index.isin(chosen.index)]
                    # mask = final_selected_no_diversity['priceUsd'].cumsum() <= total_budget
                    # final_selected_no_diversity = final_selected_no_diversity.loc[mask]

            
            final_selected_no_diversity.reset_index(drop=True, inplace=True)
            all_bo_knapsack_no_diversity = pd.concat([all_bo_knapsack_no_diversity, final_selected_no_diversity])
            all_bo_knapsack_no_diversity.to_csv(checkpoint_dir + 'all_bo_knapsack_no_diversity.csv', index=False)

            #print(f'Knapsack Cost: {sum(final_selected_no_diversity['priceUsd'])}')

            print('Knapsack Cost: %s'%(sum(final_selected_no_diversity['priceUsd'])))

            ## Run MultiObjective Knapsack
            #max_value, selected_items, achieved_values = multi_objective_knapsack([activity, diversity], costs, total_budget)
            max_value, selected_items, achieved_values = multi_objective_knapsack([activity, diversity], costs, (iteration_budget - fixed_cost))
            final_selected = results.iloc[selected_items]
            ## Add water mols
            print('Refitting the Bayesian Optimizer. ')
            if(len(final_selected) < plate_size):
                #if(sum(final_selected['priceUsd']) + total_cost > total_budget):
                temp_sorted_df = final_selected.sort_values('priceUsd')
                #mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                mask = temp_sorted_df['priceUsd'].cumsum() <= (iteration_budget - fixed_cost)
                chosen = temp_sorted_df.loc[mask]
                ## Checking that the iteration cost follows both the total budget and the iteration budget
                if(sum(chosen['priceUsd']) + total_cost > total_budget):
                    second_mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                    chosen = temp_sorted_df.loc[second_mask]

                final_selected = final_selected.loc[final_selected.index.isin(chosen.index)]
                    # mask = final_selected['priceUsd'].cumsum() <= total_budget
                    # final_selected = final_selected.loc[mask]

                ## Update BO with points selected before adding water mols
                optimizer.update_with_selected_subset(selected_molecules=final_selected)
                #optimizer.update_rf()

                water_df = pd.concat([water_mol]*(plate_size-len(final_selected)), ignore_index=True)
                final_selected = pd.concat([final_selected, water_df])
            else:
                ## Update BO after limiting plate size
                final_selected = final_selected[:plate_size]

                #if(sum(final_selected['priceUsd']) + total_cost > total_budget):
                temp_sorted_df = final_selected.sort_values('priceUsd')
                #mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                mask = temp_sorted_df['priceUsd'].cumsum() <= (iteration_budget - fixed_cost)
                chosen = temp_sorted_df.loc[mask]
                ## Checking that the iteration cost follows both the total budget and the iteration budget
                if(sum(chosen['priceUsd']) + total_cost > total_budget):
                    second_mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                    chosen = temp_sorted_df.loc[second_mask]
                final_selected = final_selected.loc[final_selected.index.isin(chosen.index)]
                    # mask = final_selected['priceUsd'].cumsum() <= total_budget
                    # final_selected = final_selected.loc[mask]

                optimizer.update_with_selected_subset(selected_molecules=final_selected)
                #optimizer.update_rf()

            #print(f'Multi-Objective Knapsack Cost: {sum(final_selected['priceUsd'])}')
            print('Multi-Objective Knapsack Cost: %s'%(sum(final_selected['priceUsd'])))
            
            final_selected.reset_index(drop=True, inplace=True)
            all_bo_knapsack = pd.concat([all_bo_knapsack, final_selected])
            #print(set(final_selected.columns))

            all_bo_knapsack.to_csv(checkpoint_dir + 'all_bo_knapsack.csv', index=False)
            ## Update BO with values from MultiObjective Knapsack
            print('\n')
            print('Running Random + Knapsack')
            ## Random + Knapsack 
            rand_values = sampled_random_set['Predicted_Activity'].values
            true_rand_values = sampled_random_set[target_name].values
            #rand_diversity = get_diversity(sampled_random_set, smiles_column)
            rand_diversity = get_diversity(sampled_random_set, fp_length)
            sampled_random_set['Diversity'] = rand_diversity
            rand_cost = sampled_random_set['priceUsd'].values

            #rand_max_value_no_diversity, rand_selected_items_no_diversity = knapsack(rand_values, rand_cost, total_budget)
            rand_max_value_no_diversity, rand_selected_items_no_diversity = knapsack(rand_values, rand_cost, (iteration_budget - fixed_cost))
            rand_knap_selected_no_diversity = sampled_random_set.iloc[rand_selected_items_no_diversity]
            
            ## predict activity values with RF
            rand_knap_selected_no_diversity = rand_knap_selected_no_diversity.sort_values(by=['Predicted_Activity'], ascending=False)

            # print(rand_knap_selected_no_diversity.sort_values(by=[target_name], ascending=False))
            ## Adding water mols or limiting plate size
            if(len(rand_selected_items_no_diversity) < plate_size):

                #if(sum(rand_knap_selected_no_diversity['priceUsd']) + total_cost > total_budget):
                temp_sorted_df = rand_knap_selected_no_diversity.sort_values('priceUsd')
                #mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                mask = temp_sorted_df['priceUsd'].cumsum() <= (iteration_budget - fixed_cost)
                chosen = temp_sorted_df.loc[mask]
                ## Checking that the iteration cost follows both the total budget and the iteration budget
                if(sum(chosen['priceUsd']) + total_cost > total_budget):
                    second_mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                    chosen = temp_sorted_df.loc[second_mask]

                rand_knap_selected_no_diversity = rand_knap_selected_no_diversity.loc[rand_knap_selected_no_diversity.index.isin(chosen.index)]
                    # mask = rand_knap_selected_no_diversity['priceUsd'].cumsum() <= total_budget
                    # rand_knap_selected_no_diversity = rand_knap_selected_no_diversity.loc[mask]

                water_df = pd.concat([water_mol]*(plate_size-len(rand_knap_selected_no_diversity)), ignore_index=True)
                rand_knap_selected_no_diversity = pd.concat([rand_knap_selected_no_diversity, water_df])

            else:
                rand_knap_selected_no_diversity = rand_knap_selected_no_diversity[:plate_size]

                #if(sum(rand_knap_selected_no_diversity['priceUsd']) + total_cost > total_budget):
                temp_sorted_df = rand_knap_selected_no_diversity.sort_values('priceUsd')
                #mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                mask = temp_sorted_df['priceUsd'].cumsum() <= (iteration_budget - fixed_cost)
                chosen = temp_sorted_df.loc[mask]
                ## Checking that the iteration cost follows both the total budget and the iteration budget
                if(sum(chosen['priceUsd']) + total_cost > total_budget):
                    second_mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                    chosen = temp_sorted_df.loc[second_mask]
                rand_knap_selected_no_diversity = rand_knap_selected_no_diversity.loc[rand_knap_selected_no_diversity.index.isin(chosen.index)]
                    # mask = rand_knap_selected_no_diversity['priceUsd'].cumsum() <= total_budget
                    # rand_knap_selected_no_diversity = rand_knap_selected_no_diversity.loc[mask]

            rand_knap_selected_no_diversity.reset_index(drop=True, inplace=True)
            ## Refitting the RF
            # training_fp = pd.concat([training_fp, rand_knap_selected_no_diversity])
            # train_x, train_y = get_train_target(training_fp, fp_length, target_name)
            # random_rf.fit(train_x.values, train_y)


            all_rand_knapsack_no_diversity = pd.concat([all_rand_knapsack_no_diversity, rand_knap_selected_no_diversity])
            all_rand_knapsack_no_diversity.to_csv(checkpoint_dir + 'all_rand_knapsack_no_diversity.csv', index=False)

            #print(f'Random + Knapsack Cost: {sum(rand_knap_selected_no_diversity['priceUsd'])}')
            print('Random + Knapsack Cost: %s'%(sum(rand_knap_selected_no_diversity['priceUsd'])))


            ## Run Random + MultiObjective Knapsack
            #rand_max_value, rand_selected_items, rand_achieved_values = multi_objective_knapsack([rand_values, rand_diversity], rand_cost, total_budget)
            rand_max_value, rand_selected_items, rand_achieved_values = multi_objective_knapsack([rand_values, rand_diversity], rand_cost, (iteration_budget - fixed_cost))
            rand_knap_selected = sampled_random_set.iloc[rand_selected_items]

            rand_knap_selected = rand_knap_selected.sort_values(by=['Predicted_Activity', 'Diversity'], ascending=False)
            # print(rand_knap_selected)
            # print(rand_knap_selected.sort_values(by=[target_name, 'Diversity'], ascending=False))
            ## Adding water mols or limiting plate size 
            if(len(rand_knap_selected) < plate_size):

                #if(sum(rand_knap_selected['priceUsd']) + total_cost > total_budget):
                temp_sorted_df = rand_knap_selected.sort_values('priceUsd')
                #mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                mask = temp_sorted_df['priceUsd'].cumsum() <= (iteration_budget - fixed_cost)
                chosen = temp_sorted_df.loc[mask]
                ## Checking that the iteration cost follows both the total budget and the iteration budget
                if(sum(chosen['priceUsd']) + total_cost > total_budget):
                    second_mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                    chosen = temp_sorted_df.loc[second_mask]
                rand_knap_selected = rand_knap_selected.loc[rand_knap_selected.index.isin(chosen.index)]
                    # mask = rand_knap_selected['priceUsd'].cumsum() <= total_budget
                    # rand_knap_selected = rand_knap_selected.loc[mask]

                water_df = pd.concat([water_mol]*(plate_size-len(rand_knap_selected)), ignore_index=True)
                rand_knap_selected = pd.concat([rand_knap_selected, water_df])

            else:
                rand_knap_selected = rand_knap_selected[:plate_size]

                #if(sum(rand_knap_selected['priceUsd']) + total_cost > total_budget):
                temp_sorted_df = rand_knap_selected.sort_values('priceUsd')
                #mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                mask = temp_sorted_df['priceUsd'].cumsum() <= (iteration_budget - fixed_cost)
                chosen = temp_sorted_df.loc[mask]
                ## Checking that the iteration cost follows both the total budget and the iteration budget
                if(sum(chosen['priceUsd']) + total_cost > total_budget):
                    second_mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                    chosen = temp_sorted_df.loc[second_mask]
                rand_knap_selected = rand_knap_selected.loc[rand_knap_selected.index.isin(chosen.index)]
                    # mask = rand_knap_selected['priceUsd'].cumsum() <= total_budget
                    # rand_knap_selected = rand_knap_selected.loc[mask]

            rand_knap_selected.reset_index(drop=True, inplace=True)
            ## Retraining the RF
            training_fp = pd.concat([training_fp, rand_knap_selected])
            training_fp.to_csv(checkpoint_dir + 'training_data.csv', index=False)

            train_x, train_y = get_train_target(training_fp, fp_length, target_name)
            random_rf.fit(train_x.values, train_y)

            all_rand_knapsack = pd.concat([all_rand_knapsack, rand_knap_selected])
            all_rand_knapsack.to_csv(checkpoint_dir + 'all_rand_knapsack.csv', index=False)

            knapsack_end = time.perf_counter()

            #print(f'Multi-Objective Random + Knapsack Cost: {sum(rand_knap_selected['priceUsd'])}')
            print('Multi-Objective Random + Knapsack Cost: %s'%(sum(rand_knap_selected['priceUsd'])))

            total_cost += max(final_selected_no_diversity['priceUsd'].sum(), final_selected['priceUsd'].sum(), rand_knap_selected['priceUsd'].sum(), rand_knap_selected_no_diversity['priceUsd'].sum())
            # leftover_budget = round_budget - max(final_selected_no_diversity['priceUsd'].sum(), final_selected['priceUsd'].sum())
            # print('Round Budget: ' + str(round_budget))
            # print('Leftover Budget: ' + str(leftover_budget))
            
            pos_retrieved.append((sum(rand_knap_selected[target_name]), sum(rand_knap_selected_no_diversity[target_name]),
                        sum(final_selected[target_name]), sum(final_selected_no_diversity[target_name])))
            
            with open(checkpoint_dir + "pos_retrieved.csv", "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerows(pos_retrieved)  # writes each sublist as one row

        if(stage2 == 'random'):
            print('Running Randomization Baselines. ')
            ## Discrete BO + Random Optimization --- Selecting same amount as knapsack would've selected
            bo_random_optimization = results.sample(n=plate_size, random_state=seed)
            #bo_random_optimization = randomly_select_by_cost(results, total_budget, seed=seed)
            #print(bo_random_optimization)
            ## Adding water mols or limiting plate size 
            print('Refitting the Bayesian Optimizer. ')
            if(len(bo_random_optimization) < plate_size):

                #if(sum(bo_random_optimization['priceUsd']) + total_cost > total_budget):
                temp_sorted_df = bo_random_optimization.sort_values('priceUsd')
                #print(temp_sorted_df)
                #mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                mask = temp_sorted_df['priceUsd'].cumsum() <= (iteration_budget - fixed_cost)
                chosen = temp_sorted_df.loc[mask]
                ## Checking that the iteration cost follows both the total budget and the iteration budget
                if(sum(chosen['priceUsd']) + total_cost > total_budget):
                    second_mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                    chosen = temp_sorted_df.loc[second_mask]
                bo_random_optimization = bo_random_optimization.loc[bo_random_optimization.index.isin(chosen.index)]
                #print(bo_random_optimization)
                    # mask = bo_random_optimization['priceUsd'].cumsum() <= total_budget
                    # bo_random_optimization = bo_random_optimization.loc[mask]
                ## Updating the BO before adding water mols
                optimizer.update_with_selected_subset(selected_molecules=bo_random_optimization)
                #optimizer.update_rf()

                water_df = pd.concat([water_mol]*(plate_size-len(bo_random_optimization)), ignore_index=True)
                bo_random_optimization = pd.concat([bo_random_optimization, water_df])

            else:
                bo_random_optimization = bo_random_optimization[:plate_size]

                #if(sum(bo_random_optimization['priceUsd']) + total_cost > total_budget):
                temp_sorted_df = bo_random_optimization.sort_values('priceUsd')
                #mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                mask = temp_sorted_df['priceUsd'].cumsum() <= (iteration_budget - fixed_cost)
                chosen = temp_sorted_df.loc[mask]
                ## Checking that the iteration cost follows both the total budget and the iteration budget
                if(sum(chosen['priceUsd']) + total_cost > total_budget):
                    second_mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                    chosen = temp_sorted_df.loc[second_mask]
                # chosen = temp_sorted_df[temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)]
                bo_random_optimization = bo_random_optimization.loc[bo_random_optimization.index.isin(chosen.index)]
                    # mask = bo_random_optimization['priceUsd'].cumsum() <= total_budget
                    # bo_random_optimization = bo_random_optimization.loc[mask]

                ## Updating the BO after limiting the plate size
                optimizer.update_with_selected_subset(selected_molecules=bo_random_optimization)
                #optimizer.update_rf()

            bo_random_optimization.reset_index(drop=True, inplace=True)
            all_bo_random = pd.concat([all_bo_random, bo_random_optimization])
            all_bo_random.to_csv(checkpoint_dir + 'all_bo_random.csv', index=False)
            ## Update BO with chosen points


            ## Double Random
            double_random = randomly_select_by_cost(sampled_random_set, total_budget, seed=seed)
            ## Adding water mols or limiting plate size
            if(len(double_random) < plate_size):

                #if(sum(double_random['priceUsd']) + total_cost > total_budget):
                temp_sorted_df = double_random.sort_values('priceUsd')
                #mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                mask = temp_sorted_df['priceUsd'].cumsum() <= (iteration_budget - fixed_cost)
                chosen = temp_sorted_df.loc[mask]
                ## Checking that the iteration cost follows both the total budget and the iteration budget
                if(sum(chosen['priceUsd']) + total_cost > total_budget):
                    second_mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                    chosen = temp_sorted_df.loc[second_mask]

                double_random = double_random.loc[double_random.index.isin(chosen.index)]
                    # mask = double_random['priceUsd'].cumsum() <= total_budget
                    # double_random = double_random.loc[mask]

                water_df = pd.concat([water_mol]*(plate_size-len(double_random)), ignore_index=True)
                double_random = pd.concat([double_random, water_df])

            else:
                double_random = double_random[:plate_size]

                #if(sum(double_random['priceUsd']) + total_cost > total_budget):
                temp_sorted_df = double_random.sort_values('priceUsd')
                #mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                mask = temp_sorted_df['priceUsd'].cumsum() <= (iteration_budget - fixed_cost)
                chosen = temp_sorted_df.loc[mask]
                ## Checking that the iteration cost follows both the total budget and the iteration budget
                if(sum(chosen['priceUsd']) + total_cost > total_budget):
                    second_mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                    chosen = temp_sorted_df.loc[second_mask]
                double_random = double_random.loc[double_random.index.isin(chosen.index)]
                    # mask = double_random['priceUsd'].cumsum() <= total_budget
                    # double_random = double_random.loc[mask]

            double_random.reset_index(drop=True, inplace=True)
            all_double_random = pd.concat([all_double_random, double_random])
            all_double_random.to_csv(checkpoint_dir + 'all_double_random.csv', index=False)

            total_cost += max(bo_random_optimization['priceUsd'].sum(), double_random['priceUsd'].sum())
            # leftover_budget = round_budget - max(bo_random_optimization['priceUsd'].sum(), double_random['priceUsd'].sum())
            # print('Round Budget: ' + str(round_budget))
            # print('Leftover Budget: ' + str(leftover_budget))
            

            pos_retrieved.append((sum(double_random[target_name]), sum(bo_random_optimization[target_name])))

            with open(checkpoint_dir + "pos_retrieved.csv", "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerows(pos_retrieved)  # writes each sublist as one row
        
        if(stage2 == 'greedy_cost' or stage2 == 'greedy_activity'):
            print('Running Randomization Baselines. ')
            ## Discrete BO + Random Optimization --- Selecting same amount as knapsack would've selected
            #bo_random_optimization = results.sample(n=len(final_selected), random_state=seed)
            if(stage2 == 'greedy_cost'):
                bo_greedy_optimzation_set = results.sort_values(by=['priceUsd'], ascending=True)
                #print(bo_greedy_optimzation_set)
            elif(stage2 == 'greedy_activity'):
                bo_greedy_optimzation_set = results.sort_values(by=['Activity_Uncertainty'], ascending=False)
            ## Adding water mols or limiting plate size 
            print('Refitting the Bayesian Optimizer. ')
            # if(len(bo_greedy_optimzation_set) < plate_size):

            #     #if(sum(bo_greedy_optimzation_set['priceUsd']) + total_cost > total_budget):
            #     if(stage2 == 'greedy_cost'):
            #         temp_sorted_df = bo_greedy_optimzation_set.sort_values(by=['priceUsd'], ascending=True)
            #     elif(stage2 == 'greedy_activity'):
            #         temp_sorted_df = bo_greedy_optimzation_set.sort_values(by=['Activity_Uncertainty'], ascending=False)
            #     #temp_sorted_df = bo_greedy_optimzation_set.sort_values('priceUsd').reset_index(drop=True)
            #     mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
            #     chosen = temp_sorted_df.loc[mask]
            #     bo_greedy_optimzation_set = bo_greedy_optimzation_set.loc[bo_greedy_optimzation_setf.index.isin(chosen.index)]
            #         # mask = bo_random_optimization['priceUsd'].cumsum() <= total_budget
            #         # bo_random_optimization = bo_random_optimization.loc[mask]
            #     ## Updating the BO before adding water mols
            #     optimizer.update_with_selected_subset(selected_molecules=bo_greedy_optimzation_set)
            #     #optimizer.update_rf()

            #     water_df = pd.concat([water_mol]*(plate_size-len(bo_greedy_optimzation_set)), ignore_index=True)
            #     bo_greedy_optimzation_set = pd.concat([bo_greedy_optimzation_set, water_df])

            # else:
            bo_greedy_optimzation_set = bo_greedy_optimzation_set[:plate_size]

            #if(sum(bo_greedy_optimzation_set['priceUsd']) + total_cost > total_budget):
            if(stage2 == 'greedy_cost'):
                temp_sorted_df = bo_greedy_optimzation_set.sort_values(by=['priceUsd'], ascending=True)
            elif(stage2 == 'greedy_activity'):
                temp_sorted_df = bo_greedy_optimzation_set.sort_values(by=['Activity_Uncertainty', 'priceUsd'], ascending=[False, True])
            #temp_sorted_df = bo_greedy_optimzation_set.sort_values('priceUsd').reset_index(drop=True)
            #mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
            mask = temp_sorted_df['priceUsd'].cumsum() <= (iteration_budget - fixed_cost)
            chosen = temp_sorted_df.loc[mask]
            ## Checking that the iteration cost follows both the total budget and the iteration budget
            if(sum(chosen['priceUsd']) + total_cost > total_budget):
                second_mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                chosen = temp_sorted_df.loc[second_mask]
            bo_greedy_optimzation_set = bo_greedy_optimzation_set.loc[bo_greedy_optimzation_set.index.isin(chosen.index)]
                # mask = bo_random_optimization['priceUsd'].cumsum() <= total_budget
                # bo_random_optimization = bo_random_optimization.loc[mask]

            ## Updating the BO after limiting the plate size
            optimizer.update_with_selected_subset(selected_molecules=bo_greedy_optimzation_set)
            #optimizer.update_rf()
            if(len(bo_greedy_optimzation_set) < plate_size):
                water_df = pd.concat([water_mol]*(plate_size-len(bo_greedy_optimzation_set)), ignore_index=True)
                bo_greedy_optimzation_set = pd.concat([bo_greedy_optimzation_set, water_df])

            bo_greedy_optimzation_set.reset_index(drop=True, inplace=True)
            all_greedy = pd.concat([all_greedy, bo_greedy_optimzation_set])
            all_greedy.to_csv(checkpoint_dir + 'all_greedy.csv', index=False)
            ## Update BO with chosen points

            total_cost += bo_greedy_optimzation_set['priceUsd'].sum()

            pos_retrieved.append(sum(bo_greedy_optimzation_set[target_name]))

            with open(checkpoint_dir + "pos_retrieved.csv", "a+", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(pos_retrieved)  # writes each sublist as one row


        # '''Calculate the leftover budget by the max of the chosen sets from Knapsack runs '''
        # leftover_budget = round_budget - max(final_selected_no_diversity['priceUsd'].sum(), final_selected['priceUsd'].sum(), rand_knap_selected_no_diversity['priceUsd'].sum(), rand_knap_selected['priceUsd'].sum())
        # print('Round Budget: ' + str(round_budget))
        # print('Leftover Budget: ' + str(leftover_budget))
        ''' Save the optimizer after each step'''
        optimizer.save_model(checkpoint_dir + 'optimizer.joblib')

        ## Save last iterations runtime so that it doesn't fail mid-iteration
        last_iteration_time = time.perf_counter() - iteration_start_time

        ''' Write the cost so far to a txt file and add it into checkpointing '''
        print('Total Cost: %s'%(total_cost))
        temp_cost = [total_cost]
        pd.DataFrame(temp_cost, columns=['cost']).to_csv(checkpoint_dir + 'total_cost.csv', index=False)
        del temp_cost

        ## Drop the sampled random for this iteration from the whole set 
        # random_selection_set = pd.concat([random_selection_set, sampled_random_set, sampled_random_set]).drop_duplicates(keep=False)
        print('Writing Timers. ')
        bayesian_timer = optimizer.get_timer()
        pd.DataFrame(bayesian_timer).to_csv(checkpoint_dir + 'bayesian_timers.csv', index=False)
        end_time = time.perf_counter()
        elapsed_time = end_time - start_time
        bayesian_elapsed = bayesian_end - bayesian_start
        if(stage2 == 'knapsack'):
            knapsack_elapsed = knapsack_end - knapsack_start
        with open(checkpoint_dir + 'timer.txt', 'a+') as f:
            f.write('Iteration %s: \n' % (str(current_iteration)))
            f.write(f'Total Iteration Elapsed Time: {elapsed_time:.6f} seconds' + '\n')
            f.write(f'Bayesian Optimizer Elapsed Time: {bayesian_elapsed:.6f} seconds' + '\n')
            if(stage2 == 'knapsack'):
                f.write(f'Knapsack Elapsed Time: {knapsack_elapsed:.6f} seconds' + '\n')
            f.write('\n')

        ## Testing checkpointing
        # if(current_iteration == 1):
        #     sys.exit(85)

        ##Testing Validation
        print('Testing Validation. ')
        # if(current_iteration == 0): #and current_iteration != 0):
        #     recall_rf, recall_nn = validate_prefiltering_loss(optimizer, n_test=500)
            #print('Recall is: %s'%(recall))
            #print(f"RF filtering (retains {recall:.1%} of best candidates)")

        current_iteration += 1
        ## itertation_results = pd.DataFrame()
    
    ## Write the logs 

    # recall = validate_prefiltering_loss(optimizer, n_test=500)
    # if recall < 0.90:
    #     print('Recall is: %s'%(recall))
    #     print("WARNING: RF filtering loses >10% of top GP candidates!")
    #     print("Consider: (1) No pre-filtering, (2) Less aggressive filtering, (3) Better RF")
    # else:
    #     print(f"✓ RF filtering is safe (retains {recall:.1%} of best candidates)")

    ''' Write after all the data is collected for better organization '''
    #plot_retrieved(directory, pos_retrieved, iterations)
    
    #write_logs(directory, all_results, all_bo_knapsack, all_bo_knapsack_no_diversity, all_bandit ,all_double_random, all_bo_random, all_rand_knapsack, 
    #        all_rand_knapsack_no_diversity, total_uncertainties, num_pos_samples, iterations, target_name)
    '''Test the recall of filtering at the end '''
    recall_rf, recall_nn = validate_prefiltering_loss(optimizer, n_test=1000)

    print('Writing files and moving checkpoint files to output. ')
    print(os.listdir(checkpoint_dir))
    print('Stage 2: %s'%(stage2))
    if(budget_aware == False):
        final_output_directory = directory + '/%s_unaware/'%(stage2)
        os.makedirs(final_output_directory, exist_ok = True)
    else:
        final_output_directory = directory + '/%s/'%(stage2)
        os.makedirs(final_output_directory, exist_ok = True)

    if(stage2 == 'bandit'):
        move_files(checkpoint_dir, final_output_directory)
        all_results.to_csv(final_output_directory + 'bo_selected_points.csv', index=False)
        all_bandit.to_csv(final_output_directory + 'bo_bandit_selected_points.csv', index=False)
        #np.savetxt(directory + 'bandit/uncertainties.csv', total_uncertainties, delimiter=",", fmt='%s')
        print('Moving Files: ')
        print(os.listdir(final_output_directory))
        ## Removing the empty checkpoint directory
        os.rmdir(checkpoint_dir)
    elif(stage2 == 'knapsack'):
        move_files(checkpoint_dir, final_output_directory)
        all_results.to_csv(final_output_directory + 'bo_selected_points.csv', index=False)
        all_bo_knapsack.to_csv(final_output_directory + 'bo_knapsack_selected_points.csv', index=False)
        all_bo_knapsack_no_diversity.to_csv(final_output_directory + 'bo_knapsack_selected_points_no_diversity.csv', index=False)
        all_rand_knapsack.to_csv(final_output_directory + 'random_knapsack_points.csv', index=False)
        all_rand_knapsack_no_diversity.to_csv(final_output_directory + 'random_knapsack_points_no_diversity.csv', index=False)
        #np.savetxt(directory + 'knapsack/uncertainties.csv', total_uncertainties, delimiter=",", fmt='%s') 
        print('Moving Files: ')
        print(os.listdir(final_output_directory))
        ## Removing the empty checkpoint directory
        os.rmdir(checkpoint_dir)
    elif(stage2 == 'random'):
        move_files(checkpoint_dir, final_output_directory)
        all_results.to_csv(final_output_directory + 'bo_selected_points.csv', index=False)
        all_double_random.to_csv(final_output_directory + 'double_random_points.csv', index=False)
        all_bo_random.to_csv(final_output_directory + 'bo_rand_selected_points.csv', index=False)
        #np.savetxt(directory + 'random/uncertainties.csv', total_uncertainties, delimiter=",", fmt='%s')
        print('Moving Files: ')
        print(os.listdir(final_output_directory))
        ## Removing the empty checkpoint directory
        os.rmdir(checkpoint_dir)

    elif(stage2 == 'greedy_cost' or stage2 == 'greedy_activity'):
        move_files(checkpoint_dir, final_output_directory)
        all_results.to_csv(final_output_directory + 'bo_selected_points.csv', index=False)
        all_greedy.to_csv(final_output_directory + 'bo_greedy_points.csv', index=False)
        print('Moving Files: ')
        print(os.listdir(final_output_directory))
        ## Removing the empty checkpoint directory
        os.rmdir(checkpoint_dir)
    else:
        print('A valid filtering algorithm for Stage 2 needs to be chosen. ')


                        
