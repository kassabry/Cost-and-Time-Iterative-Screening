import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import seaborn as sns
from collections import Counter
import math
import sys
import argparse
from pandas.errors import DtypeWarning
import warnings

warnings.simplefilter(action='ignore', category=DtypeWarning)

# Fingerprint columns
FINGERPRINT_COLS = [f'pos_{i}' for i in range(1, 1025)]


def tanimoto_dissimilarity(X, Y, X_batch_size=50, Y_batch_size=50):
    """
    Computes tanimoto dissimilarity between two vectors. 
    """
    n_features = X.shape[-1]
    if X.ndim == 1:
        X = X.reshape(-1, n_features)
    if Y.ndim == 1:
        Y = Y.reshape(-1, n_features)    
    tan_sim = []
    X_total_batches = X.shape[0] // X_batch_size + 1
    Y_total_batches = Y.shape[0] // Y_batch_size + 1
    for X_batch_i in range(X_total_batches):
        X_start_idx = X_batch_i * X_batch_size
        X_end_idx = min((X_batch_i + 1) * X_batch_size, X.shape[0])
        X_batch = X[X_start_idx:X_end_idx, :].astype(np.float32)
        for Y_batch_i in range(Y_total_batches):
            Y_start_idx = Y_batch_i * Y_batch_size
            Y_end_idx = min((Y_batch_i + 1) * Y_batch_size, Y.shape[0])
            Y_batch = Y[Y_start_idx:Y_end_idx, :].astype(np.float32)
            
            # adapted from: https://github.com/deepchem/deepchem
            numerator = np.dot(X_batch, Y_batch.T).flatten()
            denominator = n_features - np.dot(1 - X_batch, (1 - Y_batch).T).flatten()
            
            tan_sim.append(numerator / denominator)
    tan_sim = np.hstack(tan_sim)
    return 1.0 - tan_sim


def tanimoto_similarity(X, Y, X_batch_size=50, Y_batch_size=50):
    """
    Computes tanimoto similarity (1 - dissimilarity) between two vectors.
    """
    return 1.0 - tanimoto_dissimilarity(X, Y, X_batch_size, Y_batch_size)

def calculate_average_pairwise_similarity(fingerprints):
    """
    Calculate the average pairwise Tanimoto similarity for a set of fingerprints.
    
    Parameters:
    -----------
    fingerprints : np.ndarray
        Array of shape (n_samples, n_features) containing fingerprint vectors
    
    Returns:
    --------
    float : Average pairwise Tanimoto similarity (excluding self-comparisons)
    """
    if fingerprints.shape[0] < 2:
        return np.nan  # Need at least 2 molecules to compute pairwise similarity
    
    # Compute all pairwise similarities
    similarities = tanimoto_similarity(fingerprints, fingerprints)
    
    # Reshape to matrix form
    n = fingerprints.shape[0]
    sim_matrix = similarities.reshape(n, n)
    
    # Get upper triangle indices (excluding diagonal - self-comparisons)
    upper_tri_indices = np.triu_indices(n, k=1)
    pairwise_sims = sim_matrix[upper_tri_indices]
    
    return np.mean(pairwise_sims)




if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', action='store', dest='directory', required=False, default=None)
    parser.add_argument('--output_directory', action='store', dest='output', required=False, default=None)

    parser.add_argument('--AID', action='store', dest='AID', required=False, default='AID_0')
    parser.add_argument('--smiles_col', action='store', dest='smiles_col', required=False, default='PUBCHEM_EXT_DATASOURCE_SMILES')
    parser.add_argument('--target_col', action='store', dest='target_col', required=False, default='PUBCHEM_ACTIVITY_OUTCOME')

    parser.add_argument('--cluster_count', action='store', dest='clusters', required=False, default=100, type=int)
    parser.add_argument('--random_seed', action='store', dest='seed', required=False, default=0, type=int)


    given_args = parser.parse_args()
    directory = given_args.directory
    output_dir = given_args.output

    aid_no = given_args.AID
    smiles_col = given_args.smiles_col
    target_col = given_args.target_col

    cluster_count = given_args.clusters
    seed = given_args.seed

    ## The threshold for splitting between the high/low prices
    price_threshold = 500

    ### Run all the AIDs
    for file in os.listdir(directory):

        AID_no = file.split('.')[0]

        print('-----------------------------------\n')
        print(f'Running {AID_no} \n')
        print('-----------------------------------\n')
        
        filename = os.path.join(directory, file)
        full_dataset = pd.read_csv(filename, header=0)

        aid_output = f'{output_dir}/{AID_no}/'
        os.makedirs(aid_output, exist_ok=True)
        ## Cluster the dataset
        kmeans = KMeans(n_clusters=cluster_count, random_state=seed).fit(full_dataset[FINGERPRINT_COLS].values)
        full_dataset['Cluster'] = kmeans.labels_

        ## Grab the actives and split by high/low price
        active_dataset = full_dataset[full_dataset[target_col] == 1]
        
        low_active_dataset = active_dataset[active_dataset['priceUsd'] <= price_threshold]
        high_active_dataset = active_dataset[active_dataset['priceUsd'] > price_threshold]



