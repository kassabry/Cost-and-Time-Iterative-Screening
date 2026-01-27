import numpy as np
import pandas as pd
from scipy.stats import norm
import random
from tqdm import tqdm
import os
from sklearn.cluster import KMeans
# from BayesianOptimizer import BayesianOptimizer
# from SAASBO import BayesianOptimizer
# from OptimalSAASBO import OptimalBayesianOptimizer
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


class ModelBase:

    def __init__(self, 
                 filename: str,
                 checkpoint: str,
                 seed : int,
                 diversity_data : pd.DataFrame,
                 clusters : int,
                 budget : int, 
                 plate_size : int, 
                 smiles_column :str,
                 target_name : str,
                 training_data : pd.DataFrame = pd.DataFrame(),
                 num_samples : float = 1.0,
                 encoding: str = 'fingerprint',
                 encoding_length: int = 1024
                 ):
        ''' Intiialize all the variables needed for Stage 1-2'''

        self.filename = filename
        self.data_file = pd.read_csv(self.filename, header=0)
        self.checkpoint_dir = checkpoint
        self.export_data = pd.DataFrame()
        
        self.seed = seed
        pd.DataFrame([self.seed], columns=['Seed']).to_csv(self.checkpoint_dir + 'seed.csv', index=False)
        self.clusters = clusters
        
        self.training_data = training_data
        self.num_samples = num_samples
        self.diversity_data = diversity_data
        self.plate_size = plate_size

        ## Add these into the init at some point
        self.diversity_simulation_percent = 0.2
        self.diversity_simulation_cost = 2

        self.budget = budget
        self.total_cost = 0
        self.fixed_cost = 1000 ## Add into init
        self.minimum_cost = self.diversity_simulation_cost
        
        self.encoding = encoding
        self.encoding_length = encoding_length
        self.smiles_column = smiles_column
        self.target_name = target_name
        self.price_column = 'priceUsd'

        self.iteration_results = pd.DataFrame()
        self.all_results = pd.DataFrame()
        self.all_stage2_results = pd.DataFrame()
        self.all_secondary_stage2_results = pd.DataFrame()
        self.pricing_results = pd.DataFrame()
        self.all_sampled_random = pd.DataFrame()

        self.water_mol = pd.DataFrame()

        ## Add timer
        self.timer = {}

    def read_data(self):
        ''' Reads in the data from the initialized filename '''
        self.data_file = pd.read_csv(self.filename, header=0)

    def sample_dataset(self):
        ''' Samples dataset based on amount of samples asked '''
        self.data_file = self.data_file.sample(frac = self.num_samples, random_state=self.seed).reset_index(drop=True)

    def check_prices(self):
        ''' Checks if given data file has prices provided or if it needs to be read in '''
        if(self.price_column in self.data_file.columns):
            return True
        else:
            return False


    def encode_data(self, data, use_tqdm = False):
        ''' Encodes the data using encoding of choice '''
        export_data = pd.DataFrame()
        encoding_start_time = time.time()
        if(self.encoding == 'fingerprint'):
            if(use_tqdm == True):
                for fp in tqdm(smiles_to_fp(data, self.smiles_column, self.encoding_length)):
                    export_data = pd.concat([export_data, string_to_dataframe_row(fp)])
            else:
                for fp in smiles_to_fp(data, self.smiles_column, self.encoding_length):
                    export_data = pd.concat([export_data, string_to_dataframe_row(fp)])

            export_data = export_data.apply(pd.to_numeric)
            ## Read in the values that should be in the original file 
            export_data[self.smiles_column] = data[self.smiles_column].values
            export_data[self.target_name] = data[self.target_name].values
            ## Read in all the pricing information if the original file does not have it 
            if(self.check_prices()):
                export_data[self.price_column] = data[self.price_column].values
                export_data['vendor'] = data['vendor'].values
                export_data['time_days'] = data['time_days'].values

            export_data.reset_index(drop=True, inplace=True)

            self.timer['Encoding Time'] = time.time() - encoding_start_time
            
            return export_data
        ## Add more encodings later

    def get_training_set(self, num_training_samples: int = 0, num_training_pos = 0, optimizer_initialization_points = 0):
        ''' Get the training set that will be used to train the scoring function in the Optimizer '''
        if(len(self.training_data) == 0):
            ## If no training set is provided then sample from the given set with replacement for positives (assumes you have positives)
            self.full_training_set = sample_known_targets_frac(self.export_data, self.target_name, 
                                                     batch_size=num_training_samples, replacement=num_training_pos, random_seed=self.seed)
            self.train_x, self.train_y = get_train_target(self.full_training_set, self.encoding_length, self.target_name)
            self.export_data = pd.concat([self.export_data, self.full_training_set, self.full_training_set]).drop_duplicates(keep=False)
            self.optimizer_initialization_data = self.training_data.sample(frac=1).reset_index(drop=True)
            ## Write training data to checkpoint 
            self.training_data.to_csv(self.checkpoint_dir + 'training_data.csv', index=False)

            #return self.train_x, self.train_y, self.export_data

        else:
            ## Samples based on the training set provided (most likley an initial FDA screen)
            self.training_data = self.encode_data(self.training_data)

            # self.optimizer_initialization_data = sample_known_targets(self.training_data, self.target_name, 
            #                                                      batch_size=optimizer_initialization_points, replacement=1, random_seed=self.seed) ## Need to initialize the optimizer points (debating between self or external)
            self.optimizer_initialization_data = self.training_data.sample(frac=1).reset_index(drop=True)
            self.training_data = pd.concat([self.training_data, self.optimizer_initialization_data, self.optimizer_initialization_data]).drop_duplicates(keep=False)

            ## Saving training data and optimizer_initialization_data to checkpoints
            self.training_data.to_csv(self.checkpoint_dir + 'training_data.csv', index=False)
            self.optimizer_initialization_data.to_csv(self.checkpoint_dir + 'optimizer_initialization_data.csv', index=False)

            self.train_x, self.train_y = get_train_target(self.training_data, self.encoding_length, self.target_name)

            #return self.train_x, self.train_y, self.export_data
    
    def initialize_diversity_set(self, diversity_data = pd.DataFrame(), sample_diversity : bool = True):
        ''' Initialize the diversity data represents the in-house chemicals in the screening facility (i.e. Lifechem) '''
        if(sample_diversity == True):
            ## Sample the diveristy set from the export data 
            self.export_data = sample_diversity_simulation(self.export_data, self.smiles_column, self.seed, self.diversity_simulation_percent, self.diversity_simulation_cost)

            # return self.export_data

        else:
            if(self.price_column not in diversity_data.columns):
                diversity_data[self.price_column] = self.diversity_simulation_cost
                diversity_data['vendor'] = 'In House'
                diversity_data['time_days'] = 1

            encoded_diversity = self.encode_data(diversity_data)
            self.export_data = pd.concat([self.export_data, encoded_diversity])

            ## Not sure how needed this is
            self.export_data.sample(frac=1, inplace=True).reset_index(drop=True)
    
    def cluster_dataset(self, clustering : str ='kmeans'):
        ''' Clusters the dataset with potentially multiple clustering algorithms (will add approximate clustering at some point)'''
        if(clustering == 'kmeans'):
            kmeans = KMeans(n_clusters=self.clusters, random_state=self.seed).fit(self.export_data[[f'pos_{i+1}' for i in range(self.encoding_length)]].values)
            self.export_data['Cluster'] = kmeans.labels_


    def initialize_optimizer(self, bo_type='batched'):
        ''' Initialize the optimizer and return it '''

        if(bo_type == 'batched'):
            optimizer = BatchedBayesianOptimizer(
                candidate_df=self.export_data,
                feature_columns=[f'pos_{i+1}' for i in range(self.encoding_length)],
                target_column='Activity_Uncertainty',
                smiles_column=self.smiles_column,
                training_data=self.training_data,
                initialization_data = self.optimizer_initialization_data,
                true_column=self.target_name,
                acquisition_func='ucb',
                beta=2.0,
                device='cuda' if torch.cuda.is_available() else 'cpu',
                refit_interval=1,
                random_state=self.seed,
                chunk_size=1000
            )
        elif(bo_type == 'fast'):
            optimizer = FastBayesianOptimizer(
                candidate_df=self.export_data,
                feature_columns=[f'pos_{i+1}' for i in range(self.encoding_length)],
                target_column='Activity_Uncertainty',
                smiles_column=self.smiles_column,
                training_data=self.training_data,
                initialization_data = self.optimizer_initialization_data,
                true_column=self.target_name,
                acquisition_func='ucb',
                beta=2.0,
                device='cuda' if torch.cuda.is_available() else 'cpu',
                refit_interval=1,
                random_state=self.seed
            )

        return optimizer

    def intialize_experiment(self):
        ''' Running the Initialization Step'''

        ## Sample the dataset
        self.sample_dataset()

        ## Encode the datafile
        self.export_data = self.encode_data(self.data_file)

        ## Get the training data
        self.get_training_set(optimizer_initialization_points=100)

        ## Parse diversity data
        if(len(self.diversity_data) != 0):
            self.initialize_diversity_set(self.diversity_data, sample_diversity=False)
        else:
            self.initialize_diversity_set(sample_diversity=True)

        ## Cluster the dataset 
        self.cluster_dataset(clustering='kmeans')

        ## Write final set to checkpoint_dir
        self.export_data.to_csv(self.checkpoint_dir + 'candidate_set.csv', index=False)
        self.random_selection_set = self.export_data.copy()
        self.random_selection_set.to_csv(self.checkpoint_dir + 'all_random_selection.csv', index=False)

        ## Initialize Optimizer
        self.optimizer = self.initialize_optimizer()

        ## Train the RF for Optimizer
        self.optimizer.train_rf(self.train_x, self.train_y)
        ## Return everything I think