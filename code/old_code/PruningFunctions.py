import numpy as np
import pandas as pd
from scipy.stats import norm
import random
from tqdm import tqdm
import os
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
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

class PruningFunctions:

    def __init__(self,
                 training_x,
                 training_y,
                 full_data : pd.DataFrame,
                 pruning_function : str):

        self.training_x = training_x
        self.training_y = training_y

        self.full_data = full_data
        self.pruning_function = pruning_function

        pass

    def initialize_forest(self, rf = RandomForestClassifier()):
        ''' Initialize the Random Forest Classifier -- can be used to read in already known RF classifier'''

        self.rf = rf

    def train_forest(self):
        ''' Trains the Random Forest pruning function '''

        self.rf.fit(self.training_x, self.training_y)

    def prune_with_forest(self):
        ''' Prune the data with the Random Forest function'''

    def prefilter_candidates_with_forest(self, n_keep: int = 10000) -> np.ndarray:
        """
        Pre-filter candidates using fast heuristics before GP prediction.
        
        Returns:
        - Indices of candidates to keep
        """
        print(f"\n=== Pre-filtering candidates ===")
        start_time = time.time()
        
        candidate_X = self.candidate_df[self.feature_columns].values
        n_total = len(candidate_X)
        
        # Exclude already observed
        observed_X = self.observed_df[self.feature_columns].values
        is_new = ~np.any(np.all(candidate_X[:, None] == observed_X, axis=-1), axis=1)
        valid_indices = np.where(is_new)[0]
        
        print(f"Total candidates: {n_total}")
        print(f"Unobserved candidates: {len(valid_indices)}")
        
        if len(valid_indices) <= n_keep:
            print(f"No pre-filtering needed (all candidates will be scored)")
            return valid_indices
        
        # Use RF to quickly score candidates
        print(f"Using RF to score {len(valid_indices)} candidates...")
        rf_start = time.time()
        
        rf_scores = np.array([
            self.rf.predict_proba(candidate_X[idx].reshape(1, -1))[0][1]
            for idx in valid_indices
        ])
        
        rf_time = time.time() - rf_start
        print(f"RF scoring completed in {rf_time:.1f}s ({rf_time/len(valid_indices)*1000:.2f}ms per candidate)")
        
        # Keep top N by RF score + some random exploration
        n_top = int(n_keep * 0.9)  # 90% best by RF
        n_random = n_keep - n_top   # 10% random exploration
        
        top_indices = np.argsort(rf_scores)[-n_top:]
        
        # Random exploration from remaining
        remaining = np.setdiff1d(np.arange(len(valid_indices)), top_indices)
        if len(remaining) > n_random:
            random_indices = np.random.choice(remaining, n_random, replace=False)
        else:
            random_indices = remaining
        
        selected_local = np.concatenate([top_indices, random_indices])
        selected_global = valid_indices[selected_local]
        
        total_time = time.time() - start_time
        print(f"Pre-filtering completed in {total_time:.1f}s")
        print(f"Kept {len(selected_global)}/{len(valid_indices)} candidates ({len(selected_global)/len(valid_indices)*100:.1f}%)")
        print(f"  - Top RF scores: {n_top}")
        print(f"  - Random exploration: {len(random_indices)}")
        
        return selected_global