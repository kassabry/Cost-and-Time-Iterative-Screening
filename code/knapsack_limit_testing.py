import numpy as np
import pandas as pd
from scipy.stats import norm
import random
from tqdm import tqdm
import os
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from pipeline_utils import *
from knapsack_utils import knapsack, multi_objective_knapsack
import argparse
import sys
import time
import csv

def get_memory_requirement(values, capacity, time, outfile):
    ''' Calculate memory requirement needed for knapsack problems'''
    n = len(values)
    precision = 1
    scaled_capacity = int(capacity * precision)
    
    # Estimate memory requirements for full DP (in GB)
    # float32 = 4 bytes per element
    memory_required_gb = ((n+1) * (scaled_capacity+1) * 4) / (1024**3)
    
    with open(outfile, 'a+') as file:
        file.write(f'Knapsack problem: {n} items, capacity ${capacity:.2f} \n')
        file.write(f'Estimated full DP memory: {memory_required_gb:.2f} GB \n')
        file.write(f'Time Taken for run: {time:.2f} or {(time / 60):2f} \n')
        file.write('Maximum Items that would fit into different memory requirements: \n')
        for limit in [5.0, 10.0, 25.0, 50.0]:
            max_items = int((limit * (1024**3)) / (scaled_capacity * 4))
            file.write(f'Max items for {limit} GB --> {max_items} \n')

        file.write('\n')
        


### Testing
### python knapsack_limit_testing.py --filename ../data/assays_wo_fda/AID_1454.csv --training_data ../data/fda/FDA_AID_1454.csv --num_clusters 100 --seed 2818 --target_column PUBCHEM_ACTIVITY_OUTCOME --checkpoint_dir knapsack_limit_tests/ --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES 
if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--filename', action='store',  dest='filename', required=True)
    parser.add_argument('--checkpoint_dir', action='store', dest='checkpoint', required=True)
    parser.add_argument('--training_data', action='store', dest='training_data', required=False, default='None')
    parser.add_argument('--num_samples', action='store', dest='num_samples', required=False, default=1.0) 
    parser.add_argument('--seed', action='store', dest='seed', required=False, default=None) 
    parser.add_argument('--fp_length', action='store', dest='fp_length', required=False, default=1024) 
    parser.add_argument('--smiles_column', action='store', dest='smiles_column', required=False, default='SMILES') 
    parser.add_argument('--target_column', action='store', dest='target', required=True, default='Keck_Pria_AS_Retest')
    parser.add_argument('--num_clusters', action='store', dest='clusters', required=False, default=100)
    
    
    given_args = parser.parse_args()
    filename = str(given_args.filename)
    checkpoint = str(given_args.checkpoint)

    num_samples = float(given_args.num_samples)
    seed = given_args.seed
    fp_length = int(given_args.fp_length)
    smiles_column = given_args.smiles_column
    target_name = str(given_args.target)

    clusters = int(given_args.clusters)

    replacement = True

    plate_size = 80
    #total_budget = 10000
    fixed_cost = 1250
    #total_cost = 0

    diversity_simulation_percent = 0.2
    diversity_simulation_cost = 2
    diversity_smiles_colum = 'SMILES'

    minimum_cost = diversity_simulation_cost

    if(given_args.training_data != 'None'):
        training_data = pd.read_csv(given_args.training_data, header=0) ## This is where the FDA training set would go
    else:
        training_data = given_args.training_data

    training_fp = pd.DataFrame()
    
    #random_oversample = int(given_args.random_oversample)
    random_oversample = int(num_samples)
    random_rf = RandomForestClassifier(n_estimators=8000, max_features='log2', min_samples_leaf=1, class_weight='balanced', n_jobs=-1)


    code_start_time = time.perf_counter()

    ### Declaring this above if statement to avoid problems since these are the only ones saved in checkpointing
    checkpoint_dir = checkpoint
    

    ## This should make it easier to run // I don't think this solves the problem of submission I've been having
    if(os.path.isdir(checkpoint_dir) == False):
        os.makedirs(checkpoint_dir, exist_ok=False)
    if(seed != None and str(seed).lower() != 'random'):
        seed = int(seed)
    if(str(seed).lower() == 'random' or seed == None):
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

    num_pos_samples = 1
    

    ## Initialize directory to put results in
    #directory = '%s/%s_%s_%s_%s/'%(outfile, seed, num_samples, total_budget, iterations)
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

    #sampled_price_merged = sampled_price_merged[:5000]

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

    training_fp = combine_into_fp_df(training_data, smiles_column, target_name, fp_length=fp_length, calc_smiles=True)
    train_x, train_y = get_train_target(training_fp, fp_length, target_name)
    new_fingerprints = fingerprint_df.copy()
    training_fp.to_csv(checkpoint_dir + 'training_data.csv', index=False)

    print('Simulating the Diversity Data. ')
    new_fingerprints = sample_diversity_simulation(new_fingerprints, smiles_column, seed, diversity_simulation_percent, diversity_simulation_cost)

    new_fingerprints.to_csv(checkpoint_dir + 'new_fingerprints.csv', index=False)

    print('Clustering the Dataset. ')
    kmeans = KMeans(n_clusters=clusters, random_state=seed).fit(new_fingerprints[[f'pos_{i+1}' for i in range(fp_length)]].values)
    new_fingerprints['Cluster'] = kmeans.labels_
    ## Adding a random set to select from

    training_fp_copy = training_fp.copy()
    new_fingerprints_for_random = new_fingerprints.copy()
    new_fingerprints_for_random.to_csv(checkpoint_dir + 'all_random_selection.csv', index=False)
    

    ## Train the random forest for scoring 
    print('Training Random Forest.')
    random_rf.fit(train_x.values, train_y)
    for sample_amount in [250, 500, 1000, 2500, 5000, 10000]:
    #for sample_amount in [1000, 2500, 5000, 10000, 25000, 50000, len(new_fingerprints)]:

        print(f'Number of Samples: {sample_amount} \n')
        checkpoint_dir = checkpoint + f'/{sample_amount}/'
        os.makedirs(checkpoint_dir)

        all_results = pd.DataFrame()
        all_sampled_random = pd.DataFrame()
        all_rand_knapsack = pd.DataFrame()
        all_rand_knapsack_no_diversity = pd.DataFrame()

        new_fingerprints_for_random = new_fingerprints.copy()
        #new_fingerprints_for_random.to_csv(checkpoint_dir + 'all_random_selection.csv', index=False)

        iteration = 0
        total_budget = 100000
        total_cost = 0


        while (total_cost + minimum_cost) < total_budget:
            #for iter in range(start_iteration, iterations):
            ## Adding in the fixed cost of doing a screening at the start of every run
            iteration_start_time = time.perf_counter()
            total_cost += fixed_cost
            ## Checking to see if another iteration would break the budget
            if(total_cost >= total_budget):
                print('Cannot afford another iteration with the given fixed costs')
                total_cost -= fixed_cost
                break

            if(replacement == False):
                new_fingerprints_for_random, sampled_random_set = get_samples(new_fingerprints_for_random, samples=sample_amount, seed=seed)
            else:
                ## Removing molecules that were selected any round
                new_fingerprints_for_random = new_fingerprints.copy() 
                if(iteration != 0):
                    new_fingerprints_for_random = new_fingerprints_for_random[~new_fingerprints_for_random[smiles_column].isin(all_rand_knapsack_no_diversity[smiles_column])]
                    new_fingerprints_for_random = new_fingerprints_for_random[~new_fingerprints_for_random[smiles_column].isin(all_rand_knapsack[smiles_column])]

                sampled_random_set = new_fingerprints_for_random.sample(n=sample_amount, random_state = seed)

            sampled_random_set.dropna(subset=['priceUsd'], inplace=True)
            sampled_random_set.loc[:, ['Iteration']] = iteration
            try:
                sampled_random_set['Predicted_Activity'] = random_rf.predict_proba(sampled_random_set[[f'pos_{i+1}' for i in range(fp_length)]].values)[:, 1]
            except:
                sampled_random_set['Predicted_Activity'] = random_rf.predict_proba(sampled_random_set[[f'pos_{i+1}' for i in range(fp_length)]].values)[:, 0]
                print('No postive samples found. ')

            sampled_random_set.to_csv(checkpoint_dir + 'sampled_random.csv', index=False)
            all_sampled_random = pd.concat([all_sampled_random, sampled_random_set])
            all_sampled_random.to_csv(checkpoint_dir + 'all_sampled_random.csv', index=False)

            '''Random + Knapsack'''
            rand_values = sampled_random_set['Predicted_Activity'].values
            true_rand_values = sampled_random_set[target_name].values
            #rand_diversity = get_diversity(sampled_random_set, smiles_column)
            print('Calculating Diversity')
            diversity_time = time.time()
            rand_diversity = get_diversity(sampled_random_set, fp_length)
            print(f'Time taken to calculate diversity: {(time.time() - diversity_time)}')
            sampled_random_set['Diversity'] = rand_diversity
            rand_cost = sampled_random_set['priceUsd'].values

            single_objective_time = time.time()
            print('Calculating Single-Objective Knapsack')
            rand_max_value_no_diversity, rand_selected_items_no_diversity = knapsack(rand_values, rand_cost, total_budget)
            rand_knap_selected_no_diversity = sampled_random_set.iloc[rand_selected_items_no_diversity]
            single_objective_total_time = time.time() - single_objective_time

            get_memory_requirement(rand_values, total_budget, single_objective_total_time, checkpoint_dir + 'memory_requirement_single_objective.txt')
            
            ## predict activity values with RF
            rand_knap_selected_no_diversity = rand_knap_selected_no_diversity.sort_values(by=['Predicted_Activity'], ascending=False)

            # print(rand_knap_selected_no_diversity.sort_values(by=[target_name], ascending=False))
            ## Adding water mols or limiting plate size
            if(len(rand_selected_items_no_diversity) < plate_size):

                #if(sum(rand_knap_selected_no_diversity['priceUsd']) + total_cost > total_budget):
                temp_sorted_df = rand_knap_selected_no_diversity.sort_values('priceUsd')
                mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                chosen = temp_sorted_df.loc[mask]
                rand_knap_selected_no_diversity = rand_knap_selected_no_diversity.loc[rand_knap_selected_no_diversity.index.isin(chosen.index)]
                    # mask = rand_knap_selected_no_diversity['priceUsd'].cumsum() <= total_budget
                    # rand_knap_selected_no_diversity = rand_knap_selected_no_diversity.loc[mask]

            else:
                rand_knap_selected_no_diversity = rand_knap_selected_no_diversity[:plate_size]

                #if(sum(rand_knap_selected_no_diversity['priceUsd']) + total_cost > total_budget):
                temp_sorted_df = rand_knap_selected_no_diversity.sort_values('priceUsd')
                mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                chosen = temp_sorted_df.loc[mask]
                rand_knap_selected_no_diversity = rand_knap_selected_no_diversity.loc[rand_knap_selected_no_diversity.index.isin(chosen.index)]
                    # mask = rand_knap_selected_no_diversity['priceUsd'].cumsum() <= total_budget
                    # rand_knap_selected_no_diversity = rand_knap_selected_no_diversity.loc[mask]
            
            rand_knap_selected_no_diversity.reset_index(drop=True, inplace=True)
            ## Refitting the RF
            training_fp = pd.concat([training_fp, rand_knap_selected_no_diversity])
            # train_x, train_y = get_train_target(training_fp, fp_length, target_name)
            # random_rf.fit(train_x.values, train_y)



            all_rand_knapsack_no_diversity = pd.concat([all_rand_knapsack_no_diversity, rand_knap_selected_no_diversity])
            all_rand_knapsack_no_diversity.to_csv(checkpoint_dir + 'all_rand_knapsack_no_diversity.csv', index=False)
            print('#######################')
            '''Run Random + MultiObjective Knapsack'''
            multi_objective_time = time.time()
            print('Calculating Multi-Objective Knapsack')
            rand_max_value, rand_selected_items, rand_achieved_values = multi_objective_knapsack([rand_values, rand_diversity], rand_cost, total_budget)
            rand_knap_selected = sampled_random_set.iloc[rand_selected_items]
            multi_objective_end_time = time.time() - multi_objective_time

            get_memory_requirement(rand_values, total_budget, multi_objective_end_time, checkpoint_dir + 'memory_requirement_multi_objective.txt')

            rand_knap_selected = rand_knap_selected.sort_values(by=['Predicted_Activity', 'Diversity'], ascending=False)
            # print(rand_knap_selected)
            # print(rand_knap_selected.sort_values(by=[target_name, 'Diversity'], ascending=False))
            ## Adding water mols or limiting plate size 
            if(len(rand_knap_selected) < plate_size):

                #if(sum(rand_knap_selected['priceUsd']) + total_cost > total_budget):
                temp_sorted_df = rand_knap_selected.sort_values('priceUsd')
                mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                chosen = temp_sorted_df.loc[mask]
                rand_knap_selected = rand_knap_selected.loc[rand_knap_selected.index.isin(chosen.index)]
                    # mask = rand_knap_selected['priceUsd'].cumsum() <= total_budget
                    # rand_knap_selected = rand_knap_selected.loc[mask]

            else:
                rand_knap_selected = rand_knap_selected[:plate_size]

                #if(sum(rand_knap_selected['priceUsd']) + total_cost > total_budget):
                temp_sorted_df = rand_knap_selected.sort_values('priceUsd')
                mask = temp_sorted_df['priceUsd'].cumsum() <= (total_budget - total_cost)
                chosen = temp_sorted_df.loc[mask]
                rand_knap_selected = rand_knap_selected.loc[rand_knap_selected.index.isin(chosen.index)]
                    # mask = rand_knap_selected['priceUsd'].cumsum() <= total_budget
                    # rand_knap_selected = rand_knap_selected.loc[mask]

            rand_knap_selected.reset_index(drop=True, inplace=True)
            # ## Retraining the RF
            training_fp = pd.concat([training_fp, rand_knap_selected])
            training_fp.to_csv(checkpoint_dir + 'training_data.csv', index=False)

            train_x, train_y = get_train_target(training_fp, fp_length, target_name)
            random_rf.fit(train_x.values, train_y)

            all_rand_knapsack = pd.concat([all_rand_knapsack, rand_knap_selected])
            all_rand_knapsack.to_csv(checkpoint_dir + 'all_rand_knapsack.csv', index=False)

            total_cost += max(rand_knap_selected['priceUsd'].sum(), rand_knap_selected_no_diversity['priceUsd'].sum())
            # leftover_budget = round_budget - max(final_selected_no_diversity['priceUsd'].sum(), final_selected['priceUsd'].sum())
            # print('Round Budget: ' + str(round_budget))
            # print('Leftover Budget: ' + str(leftover_budget))
            
            pos_retrieved.append((sum(rand_knap_selected[target_name]), sum(rand_knap_selected_no_diversity[target_name])))

            print(f'Random + Knapsack retrieved {sum(rand_knap_selected[target_name])} actives at iteration {iteration} \n')
            print(f'Random + Knapsack (no diversity) retrieved {sum(rand_knap_selected_no_diversity[target_name])} actives at iteration {iteration} \n')

            with open(checkpoint_dir + "pos_retrieved.csv", "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerows(pos_retrieved)  # writes each sublist as one row

            print(f'Total Cost at Iteration {iteration}: {total_cost} \n')
            
            iteration += 1

        print('------------------------------------- \n')