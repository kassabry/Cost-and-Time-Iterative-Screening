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


class Stage1(ModelBase):

    def __init__(self,
                 bo_points, 
                 *args, **kwargs):

        super().__init__(*args, **kwargs)
        #self.optimizer = optimizer

        self.total_uncertainties = []
        self.total_iterations = []
        self.bo_points = bo_points

    def initialize_random_set(self, current_iteration):
        ''' Initialize the random set for comparison that will be in comparison to the Optimizer's points '''
        self.export_data, self.sampled_random_set = get_samples(self.export_data, samples=self.bo_points, seed=self.seed)
        self.sampled_random_set.loc[:, ['Iteration']] = current_iteration
        self.sampled_random_set.to_csv(self.checkpoint_dir + 'sampled_random.csv', index=False)

        self.all_sampled_random = pd.concat([self.all_sampled_random, self.sampled_random_set])
        self.all_sampled_random.to_csv(self.checkpoint_dir + 'all_sampled_random.csv', index=False)

    def return_optimizer(self):
        ''' Returns the Optimizer to be used in other classes'''
        return self.optimizer

    def run(self, current_iteration):
        ''' Run the Stage 1 experiment'''
        ## Initialize a timer
        bayesian_start = time.time()

        ## Initialize the optimizer if it is the first iteration
        if(current_iteration == 0):
            print('Initializing the Optimizer. ')
            self.optimizer.initialize_optimizer()

        ## Get the BO points from this iteration in batch form
        self.iteration_results = self.optimizer.suggest_batch(n_suggestions=self.bo_points, diversity_weight=0.4)

        ## Get the uncertainties and record them for plotting
        iteration_uncertainties = self.iteration_results['Uncertainty'].tolist()
        print('Bayesian Optimizer Elapsed Time: %s'%(time.time() - bayesian_start))
        self.total_uncertainties.extend(iteration_uncertainties[-self.bo_points:])
        self.total_iterations.extend([current_iteration] * len(iteration_uncertainties[-self.bo_points:]))

        ## Write to a checkpointing dataframe
        pd.DataFrame({'Uncertainties' : self.total_uncertainties, 'Iteration' : self.total_iterations}).to_csv(self.checkpoint_dir + 'total_uncertainties.csv', index=False)

        ## Assign iteration to results and drop NaNs
        self.iteration_results.loc[:, ['Iteration']] = current_iteration
        self.iteration_results.dropna(subset=['Activity_Uncertainty'], inplace=True) ## Add dropping NaN pricing in stage 2
        self.all_results = pd.concat([self.all_results, self.iteration_results])
        self.all_results.to_csv(self.checkpoint_dir + 'all_results.csv', index=False)

        ## Initialize the water_mol that acts as a filler molecule
        self.water_mol = initialize_water_mol(self.export_data, self.smiles_column, self.target_name, current_iteration, self.encoding_length)
        
