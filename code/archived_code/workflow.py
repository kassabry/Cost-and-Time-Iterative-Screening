import numpy as np
import pandas as pd
from scipy.stats import norm
import random
from tqdm import tqdm
import os
from sklearn.cluster import KMeans
import torch
import argparse
import sys
import time
import tarfile
import csv
import json

from FastBO import FastBayesianOptimizer
from BatchedBO import BatchedBayesianOptimizer
from MultiArmedBandit import MultiArmedBandit
from pipeline_utils import *
from knapsack_utils import *
from IntializeExperiment import ModelBase
from Stage1 import Stage1
from Stage2 import Stage2

## Loading config helper function
def load_config(config_path):
    """Load configuration from JSON file."""
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config

### python main.py --filename [Filename] --output_directory [Directory] 
### Testing
### python main.py --filename ../data/price_merged.csv --output_directory ../output --num_samples 5000 --num_pos_samples 1.0 --num_clusters 10 --seed random --budget 10000 --iterations 2 --bo_points 100 --target_column Keck_Pria_AS_Retest --job_id 5 --process_id 5 --stage2 random
if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', action='store', dest='config', required=False)

    parser.add_argument('--filename', action='store',  dest='filename', type=str)
    parser.add_argument('--output_directory', action='store', dest='outfile', type=str)
    parser.add_argument('--training_data', action='store', dest='training_data', type=str)
    parser.add_argument('--checkpoint_dir', action='store', dest='checkpoint', type=str)

    parser.add_argument('--diversity_data', action='store', dest='diversity_data', type=str)
    parser.add_argument('--simulation_percent', action='store', dest='simulation_percent', type=float)
    parser.add_argument('--simulation_cost', action='store', dest='simulation_cost', type=int)

    parser.add_argument('--seed', action='store', dest='seed') 
    parser.add_argument('--fp_length', action='store', dest='fp_length', type=int)
    parser.add_argument('--encoding', action='store', dest='encoding') 
    parser.add_argument('--smiles_column', action='store', dest='smiles_column') 
    parser.add_argument('--target_column', action='store', dest='target')
    
    parser.add_argument('--num_samples', action='store', dest='num_samples', type=float) 
    parser.add_argument('--num_pos_samples', action='store', dest='num_pos_samples', type=float) 
    parser.add_argument('--num_training_samples', action='store', dest='num_training_samples', type=float)
    parser.add_argument('--num_training_pos', action='store', dest='num_training_pos', type=float)
    parser.add_argument('--bo_points', action='store', dest='bo_points', type=int)

    parser.add_argument('--budget', action='store', dest='budget')
    parser.add_argument('--iterations', action='store', dest='iterations', type=int)
    parser.add_argument('--num_clusters', action='store', dest='clusters', type=int)

    parser.add_argument('--job_id', action='store', dest='job_id')
    parser.add_argument('--process_id', action='store', dest='process_id')

    parser.add_argument('--stage2', action='store', dest='stage2')

    parser.add_argument('--budget_aware', action='store', dest='budget_aware')
    parser.add_argument('--end_iteration', action='store', dest='end_iteration', type=int)
    
    
    given_args = parser.parse_args()

    # Load config file if provided
    if given_args.config:
        config = load_config(given_args.config)
    else:
        config = {}

    # Helper function to get value (command-line arg overrides config file)
    def get_value(arg_value, config_key, default=None):
        if arg_value is not None:
            return arg_value
        return config.get(config_key, default)
    
    # Extract values (command-line args override config file)
    filename = str(get_value(given_args.filename, 'filename', ''))
    outfile = str(get_value(given_args.outfile, 'output_directory', ''))
    checkpoint = str(get_value(given_args.checkpoint, 'checkpoint_dir', ''))

    num_samples = float(get_value(given_args.num_samples, 'num_samples', 1.0))
    num_pos_samples = float(get_value(given_args.num_pos_samples, 'num_pos_samples', 1.0))
    num_training_samples = float(get_value(given_args.num_training_samples, 'num_training_samples', 0.05))
    num_training_pos = float(get_value(given_args.num_training_pos, 'num_training_pos', 0.05))
    seed = get_value(given_args.seed, 'seed', None)
    fp_length = int(get_value(given_args.fp_length, 'fp_length', 1024))
    smiles_column = get_value(given_args.smiles_column, 'smiles_column', 'SMILES')
    clusters = int(get_value(given_args.clusters, 'num_clusters', 100))
    bo_points = int(get_value(given_args.bo_points, 'bo_points', 500))
    iterations = int(get_value(given_args.iterations, 'iterations', 25))
    target_name = str(get_value(given_args.target, 'target_column', 'Keck_Pria_AS_Retest'))
    job_id = get_value(given_args.job_id, 'job_id', 0)
    process_id = get_value(given_args.process_id, 'process_id', 0)

    budget_str = str(get_value(given_args.budget, 'budget', 200000))
    if budget_str.lower() != 'none':
        total_budget = int(budget_str)
    else:
        total_budget = 100000000000000000000000000

    budget_aware = str_to_bool(get_value(given_args.budget_aware, 'budget_aware', 'True'))
    end_iteration = int(get_value(given_args.end_iteration, 'end_iteration', 50))

    stage2 = get_value(given_args.stage2, 'stage2', 'bandit')
    plate_size = 80
    fixed_cost = 500

    training_data_path = get_value(given_args.training_data, 'training_data', 'None')
    if training_data_path != 'None':
        training_data = pd.read_csv(training_data_path, header=0)
    else:
        training_data = training_data_path

    training_fp = pd.DataFrame()

    diversity_data = get_value(given_args.diversity_data, 'diversity_data', False)
    diversity_simulation_percent = get_value(given_args.simulation_percent, 'simulation_percent', 0.2)
    diversity_simulation_cost = get_value(given_args.simulation_cost, 'simulation_cost', 1)

    optimizer_initialization_points = 100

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

    ''' Split the Bayesian Optimizer Points into Selected and Initiated'''
    bo_points_initialized = 10
    bo_points_selected = bo_points - bo_points_initialized
    
    checkpoint_dir = checkpoint


    ### Initializing the workflow

    base_model = ModelBase(
                    filename=filename,
                    checkpoint=checkpoint_dir,
                    seed=seed,
                    diversity_data=diversity_data,
                    clusters=clusters,
                    budget=total_budget,
                    plate_size=plate_size,
                    smiles_column=smiles_column,
                    target_name=target_name,
                    training_data=training_data,
                    num_samples=num_samples,
                    encoding='fingerprint',
                    encoding_length=fp_length
                )
    
    base_model.intialize_experiment()
    
    bo_base = Stage1(base_model, bo_points=bo_points)

    current_iteration = 0
    while(total_cost < total_budget):

        bo_base.run(current_iteration=current_iteration)

        ## Get pricing data
        updated_priced_data, updated_random_data = ## Get pricing data function

        stage2_base = Stage2(bo_base, stage2=stage2, bo_points=bo_points)
        stage2_base.run_stage2(current_iteration=current_iteration, updated_priced_data=d, updated_random_data=d)
