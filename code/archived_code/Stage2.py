import numpy as np
import pandas as pd
from scipy.stats import norm
import random
from tqdm import tqdm
import os
from sklearn.cluster import KMeans
from IntializeExperiment import ModelBase
from FastBO import FastBayesianOptimizer
from BatchedBO import BatchedBayesianOptimizer
# from SparseBO import SparseBayesianOptimizer
# from SlidingBO import SlidingWindowOptimizer
from MultiArmedBandit import MultiArmedBandit
from pipeline_utils import *
from knapsack_utils import *
import torch
import argparse
import sys
import time
import tarfile
import csv

''' Modify all the file names of the save files to something universal across all the methods'''

class Stage2(ModelBase):

    def __init__(self,
                 stage2 : str, 
                 bo_points : int,
                 priced_data : pd.DataFrame = pd.DataFrame(), 
                 random_priced_data : pd.DataFrame = pd.DataFrame(),
                 *args, **kwargs):

        super().__init__(*args, **kwargs)
        self.bo_points = bo_points

        self.priced_data = priced_data
        self.random_priced_data = random_priced_data

        self.stage2 = stage2
        self.pos_retrieved = []
        self.stage2_results = pd.DataFrame()
        self.secondary_stage2_results = pd.DataFrame()

    ## I need a load/save checkpoint functions

    def update_priced_data(self, updated_priced : pd.DataFrame, updated_random_priced : pd.DataFrame):
        ''' Updating the Priced Data from the API runs'''
        self.priced_data = updated_priced
        self.random_priced_data = updated_random_priced

    def initialize_bandit(self):
        ''' Initialize the Bandit Algorithm if the Stage 2 is a Bandit'''

        self.mab = MultiArmedBandit(candidate_df=self.priced_data,
            clusters = self.clusters,
            budget = self.budget,
            plate_size = self.plate_size,
            seed = self.seed, 
            cluster_column='Cluster',
            activity_column='Activity_Uncertainty')
        
    def parse_prices(self, dataframe : pd.DataFrame):
        ''' Parse the prices and make sure all the prices are valid before running Stage2'''
        dataframe.dropna(subet=[self.price_column], inplace=True)
        self.priced_data = dataframe
    
    def save_results(self, stage1 = 'bo'):
        ''' Save the results to the checkpoint directory '''
        ## Reset the index and add to total results
        self.stage2_results.reset_index(drop=True, inplace=True)
        self.all_stage2_results = pd.concat([self.all_stage2_results, self.stage2_results])
        self.all_stage2_results.to_csv(self.checkpoint_dir + 'all_%s_%s.csv'%(stage1, self.stage2), index=False)

    def filter_by_price(self, dataframe = pd.DataFrame):
        ''' Filtering down each Stage2 result '''
        if(len(dataframe) == 0):
            sorted_results = self.stage2_results.sort_values(by=[self.price_column], ascending=True)
            mask = sorted_results[self.price_column].cumsum() <= (self.budget - self.total_cost)
            chosen = sorted_results.loc[mask]
            self.stage2_results = self.stage2_results.loc[self.stage2_results.index.isin(chosen.index)]
            return self.stage2_results
        else:
            sorted_results = dataframe.sort_values(by=[self.price_column], ascending=True)
            mask = sorted_results[self.price_column].cumsum() <= (self.budget - self.total_cost)
            chosen = sorted_results.loc[mask]
            dataframe = dataframe.loc[dataframe.index.isin(chosen.index)]
            return dataframe
        
    def run_bandit(self, current_iteration):
        ''' Run the Bandit version of the experiment '''

        ## Update the MAB with new results
        self.mab.update_dataframe(self.priced_data)
        ## Get bandit results
        self.stage2_results = self.mab.run_bandit(current_iteration=current_iteration)
        ## Filter down the self.stage2_results
        self.stage2_results = self.filter_by_price()
        self.stage2_results = self.stage2_results[:self.plate_size]

        ## Update the optimizer
        self.optimizer.update_with_selected_subset(selected_molecules=self.stage2_results)
        self.mab.update_bandit(update_frame=self.stage2_results, true_column=self.target_name)

        if(len(self.stage2_results) < self.plate_size):
            ## Add the water_mol filler
            print('Adding the water mols. ')
            water_df = pd.concat([self.water_mol]*(self.plate_size-len(self.stage2_results)), ignore_index=True)
            self.stage2_results = pd.concat([self.stage2_results, water_df])

        ## Wrap up iteration and update costs and save values to checkpoint directory
        self.total_cost += self.stage2_results[self.price_column].sum()
        self.mab.save_model(self.checkpoint_dir + 'mab.joblib')
        self.pos_retrieved.append(sum(self.stage2_results[self.target_name]))

        with open(self.checkpoint_dir + 'pos_retrieved.csv', 'a+', newline="") as f:
            writer = csv.writer(f)
            writer.writerow(self.pos_retrieved)

    def run_bandit_unaware(self, current_iteration):
        ''' Run the Bandit - Budget Unaware version of the experiment '''

        ## Update the MAB with new results
        self.mab.update_dataframe(self.priced_data)
        ## Get bandit results
        self.stage2_results = self.mab.run_bandit(current_iteration=current_iteration)
        ## Filter down the self.stage2_results
        self.stage2_results = self.stage2_results[:self.plate_size]
        ## Update the optimizer
        self.optimizer.update_with_selected_subset(selected_molecules=self.stage2_results)
        ## Update the MAB
        self.mab.update_bandit(update_frame=self.stage2_results, true_column=self.target_name)

        ## Wrap up iteration and update costs and save values to checkpoint directory
        self.total_cost += self.stage2_results[self.price_column].sum()
        self.mab.save_model(self.checkpoint_dir + 'mab.joblib')
        self.pos_retrieved.append(sum(self.stage2_results[self.target_name]))

        with open(self.checkpoint_dir + 'pos_retrieved.csv', 'a+', newline="") as f:
            writer = csv.writer(f)
            writer.writerow(self.pos_retrieved)


    def run_knapsack(self, current_iteration):
        ''' Run the Knapsack Stage 2'''
        
        knapsack_start_time = time.time()
        ## Grab the values needed from results
        activity = self.priced_data['Activity_Uncertainty'].tolist()
        diversity = self.priced_data['Diversity'].tolist()
        costs = self.priced_data[self.price_column].tolist()

        ## ============ Knapsack without Diversity ==================
        max_value_no_diversity, selected_items_no_diversity = knapsack(activity, costs, self.budget)
        self.secondary_stage2_results = self.priced_data.iloc[selected_items_no_diversity]

        self.secondary_stage2_results = self.filter_by_price(dataframe=self.secondary_stage2_results)
        self.secondary_stage2_results = self.secondary_stage2_results[:self.plate_size]

        ## Filter plate size and add filler mols if needed
        if(len(self.secondary_stage2_results) < self.plate_size):
    
            water_df = pd.concat([self.water_mol]*(self.plate_size-len(self.secondary_stage2_results)), ignore_index=True)
            self.secondary_stage2_results = pd.concat([self.secondary_stage2_results, water_df])

        ## Clean results and save for checkpointing
        ## Decide if I want to keep these results -- will need to initialize another all_results (all_stage2_results_secondary)
        self.secondary_stage2_results.reset_index(drop=True, inplace=True)
        self.all_secondary_stage2_results = pd.concat([self.all_secondary_stage2_results, self.secondary_stage2_results])
        self.all_secondary_stage2_results.to_csv(self.checkpoint_dir + 'all_bo_knapsack_no_diversity.csv', index=False)
        # all_bo_knapsack_no_diversity = pd.concat([all_bo_knapsack_no_diversity, self.secondary_stage2_results])
        # all_bo_knapsack_no_diversity.to_csv(self.checkpoint_dir + 'all_bo_knapsack_no_diversity.csv', index=False)


        ## ================  Multiobjective Knapsack ==========================
        max_value, selected_items, achieved_values = multi_objective_knapsack([activity, diversity], costs, self.budget)
        self.stage2_results = self.priced_data.iloc[selected_items]

        ## Filtering the stage 2 results
        self.stage2_results = self.filter_by_price(dataframe=self.stage2_results)
        self.stage2_results = self.stage2_results[:self.plate_size]
        ## Run Optimizer
        self.optimizer.update_with_selected_subset(selected_molecules=self.stage2_results)

        if(len(self.stage2_results) < self.plate_size):

            water_df = pd.concat([self.water_mol]*(self.plate_size-len(self.stage2_results)), ignore_index=True)
            self.stage2_results = pd.concat([self.stage2_results, water_df])

        self.stage2_results.reset_index(drop=True, inplace=True)
        self.all_stage2_results = pd.concat([self.all_stage2_results, self.stage2_results])

        self.all_stage2_results.to_csv(self.checkpoint_dir + 'all_bo_knapsack.csv', index=False)

        print('Knapsack Elapsed Time: %s'%(time.time() - knapsack_start_time))

        self.total_cost += max(self.secondary_stage2_results[self.price_column].sum(), self.stage2_results[self.price_column].sum())
        
        self.pos_retrieved.append((sum(self.stage2_results[self.target_name]), sum(self.secondary_stage2_results[self.target_name])))
        
        with open(self.checkpoint_dir + "pos_retrieved.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(self.pos_retrieved)  # writes 


    def run_random(self, current_iteration):
        ''' Run the Random Baselines for the Stage 2'''
        ## ============== Starting with the BO (Stage 1) -> Random (stage 2) ==============
        self.stage2_results = self.priced_data.sample(n=self.plate_size, random_state=self.seed)
        ## Filter the results
        self.stage2_results = self.filter_by_price(dataframe=self.stage2_results)
        self.stage2_results = self.stage2_results[:self.plate_size]
        ## Update Optimizer
        self.optimizer.update_with_selected_subset(selected_molecules=self.stage2_results)
        
        if(len(self.stage2_results) < self.plate_size):

            water_df = pd.concat([self.water_mol]*(self.plate_size-len(self.stage2_results)), ignore_index=True)
            self.stage2_results = pd.concat([self.stage2_results, water_df])

        self.stage2_results.reset_index(drop=True, inplace=True)
        self.all_stage2_results = pd.concat([self.all_stage2_results, self.stage2_results])
        self.all_stage2_results.to_csv(self.checkpoint_dir + 'all_bo_random.csv', index=False)

        ## =============== Double Random -- Random Selection (Stage 1) -> Random (Stage 2) =====================
        ### Cleaning the random set that would be represent the random selection in place of Bayesian Optimization
        self.random_priced_data.dropna(subset=[self.price_column], inplace=True)
        self.random_priced_data.loc[:, ['Iteration']] = current_iteration
        self.random_priced_data.to_csv(self.checkpoint_dir + 'sampled_random.csv', index=False)

        self.all_sampled_random = pd.concat([self.all_sampled_random, self.random_priced_data])
        self.all_sampled_random.to_csv(self.checkpoint_dir + 'all_sampled_random.csv', index=False)

        ## Select the set that would be the fill-in for the Stage 2 filtering
        self.secondary_stage2_results = randomly_select_by_cost(self.random_priced_data, self.budget, seed=self.seed)
        ## Filter down the set
        self.secondary_stage2_results = self.filter_by_price(dataframe=self.secondary_stage2_results)
        self.secondary_stage2_results = self.secondary_stage2_results[:self.plate_size]

        if(len(self.secondary_stage2_results) < self.plate_size):
            
            water_df = pd.concat([self.water_mol]*(self.plate_size-len(self.secondary_stage2_results)), ignore_index=True)
            self.secondary_stage2_results = pd.concat([self.secondary_stage2_results, water_df])

        self.secondary_stage2_results.reset_index(drop=True, inplace=True)
        self.all_secondary_stage2_results = pd.concat([self.all_secondary_stage2_results, self.secondary_stage2_results])
        self.all_secondary_stage2_results.to_csv(self.checkpoint_dir + 'all_double_random.csv', index=False)
        ## Decide if I want to keep these results -- will need to initialize another all_results (all_stage2_results_secondary)
        #self.all_stage2_results = pd.concat([])

        self.total_cost += max(self.stage2_results[self.price_column].sum(), self.secondary_stage2_results[self.price_column].sum())
        

        self.pos_retrieved.append((sum(self.secondary_stage2_results[self.target_name]), sum(self.stage2_results[self.target_name])))

        with open(self.checkpoint_dir + "pos_retrieved.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(self.pos_retrieved)  # writes each sublist as one row

    def run_greedy_cost(self, current_iteration):
        ''' Run the Greedy Cost Baseline for Stage 2'''
        ## Get the cheapest molecules
        bo_greedy = self.priced_data.sort_values(by=[self.price_column], ascending=True)
        bo_greedy = bo_greedy[:self.plate_size]
        ## Make sure the molecules are under budget
        bo_greedy = self.filter_by_price(dataframe=bo_greedy)
        ## Update the optimizer
        self.optimizer.update_with_selected_subset(selected_molecules=bo_greedy)

        if(len(bo_greedy) < self.plate_size):
            water_df = pd.concat([self.water_mol]*(self.plate_size-len(bo_greedy)), ignore_index=True)
            bo_greedy = pd.concat([bo_greedy, water_df])

        ## Save the results for checkpointing
        bo_greedy.reset_index(drop=True, inplace=True)
        self.all_stage2_results = pd.concat([self.all_stage2_results, bo_greedy])
        self.all_stage2_results.to_csv(self.checkpoint_dir + 'all_greedy.csv', index=False)

        ## Update persistent variables
        self.total_cost += bo_greedy[self.price_column].sum()
        self.pos_retrieved.append(sum(bo_greedy[self.target_name]))

        with open(self.checkpoint_dir + "pos_retrieved.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(self.pos_retrieved)  # writes each sublist as one row

    def run_greedy_activity(self, current_iteration):
        ''' Run the Greedy Cost Baseline for Stage 2'''
        ## Get the cheapest molecules
        bo_greedy = self.priced_data.sort_values(by=['Activity_Uncertainty'], ascending=True)
        bo_greedy = bo_greedy[:self.plate_size]
        ## Make sure the molecules are under budget --- cannot use defined method as we are also sorting by activity
        sorted_greedy =  bo_greedy.sort_values(by=['Activity_Uncertainty', self.price_column], ascending=[False, True])
        mask = sorted_greedy[self.price_column].cumsum() <= (self.budget - self.total_cost)
        chosen = sorted_greedy.loc[mask]
        bo_greedy = bo_greedy.loc[bo_greedy.index.isin(chosen.index)]
        ## Update the optimizer
        self.optimizer.update_with_selected_subset(selected_molecules=bo_greedy)

        if(len(bo_greedy) < self.plate_size):
            water_df = pd.concat([self.water_mol]*(self.plate_size-len(bo_greedy)), ignore_index=True)
            bo_greedy = pd.concat([bo_greedy, water_df])

        ## Save the results for checkpointing
        bo_greedy.reset_index(drop=True, inplace=True)
        self.all_stage2_results = pd.concat([self.all_stage2_results, bo_greedy])
        self.all_stage2_results.to_csv(self.checkpoint_dir + 'all_greedy.csv', index=False)

        ## Update persistent variables
        self.total_cost += bo_greedy[self.price_column].sum()
        self.pos_retrieved.append(sum(bo_greedy[self.target_name]))

        with open(self.checkpoint_dir + "pos_retrieved.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(self.pos_retrieved)  # writes each sublist as one row


    def run_stage2(self, current_iteration, updated_priced_data, updated_random_data):
        ''' Run the Stage 2 that can be run multiple times and based on the Stage 2 provided'''

        self.update_priced_data(updated_priced=updated_priced_data, updated_random_priced=updated_random_data)

        if(self.stage2 == 'bandit'):
            self.run_bandit(current_iteration=current_iteration)
        elif(self.stage2 == 'bandit_unaware'):
            self.run_bandit_unaware(current_iteration=current_iteration)
        elif(self.stage2 == 'knapsack'):
            self.run_knapsack(current_iteration=current_iteration)
        elif(self.stage2 == 'greedy_cost'):
            self.run_greedy_cost(current_iteration=current_iteration)
        elif(self.stage2 == 'greedy_activity'):
            self.run_greedy_activity(current_iteration=current_iteration)
        elif(self.stage2 == 'random'):
            self.run_random(current_iteration=current_iteration)
        
        else:
            print('Must specify a valid defined Stage 2 filtering algorithm. ')
            sys.exit()

