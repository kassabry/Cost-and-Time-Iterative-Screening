import pandas as pd 
import numpy as np
import os
import sys
from tqdm import tqdm, trange
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.ML.Cluster import Butina
import argparse
from collections import defaultdict
import psutil

def butina_cluster(dataframe, smiles_col = 'PUBCHEM_EXT_DATASOURCE_SMILES', cutoff=0.35):
    '''Adapted from https://github.com/PatWalters/practical_cheminformatics_tutorials '''
    mol_list = [Chem.MolFromSmiles(smi) for smi in dataframe[smiles_col].values]
    # Create Morgan fingerprint generator with radius 3 and 2048 bits
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
    # Generate fingerprints for all molecules
    print('Converting to fingerprints...')
    fp_list = []
    for m in tqdm(mol_list):
        fp_list.append(generator.GetFingerprint(m))
    #fp_list = [generator.GetFingerprint(m) for m in mol_list]
    dists = []
    nfps = len(fp_list)
    print('Calculating the similarity...')
    for i in trange(1, nfps):
        sims = DataStructs.BulkTanimotoSimilarity(fp_list[i], fp_list[:i])
        dists.extend([1-x for x in sims])
    print('Clustering the molecules... ')
    mol_clusters = Butina.ClusterData(dists, nfps, cutoff, isDistData=True)
    cluster_id_list = [0]*nfps
    print('Assigning the clusters to molecules...')
    for idx, cluster in enumerate(mol_clusters, 1):
        for member in cluster:
            cluster_id_list[member] = idx
    return cluster_id_list


def batched_butina_cluster(dataframe, smiles_col='PUBCHEM_EXT_DATASOURCE_SMILES', 
                           cutoff=0.35, batch_size=5000):
    """Memory-efficient Butina clustering using sparse neighbor lists."""
    
    # Generate fingerprints
    mol_list = [Chem.MolFromSmiles(smi) for smi in dataframe[smiles_col].values]
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
    fp_list = [generator.GetFingerprint(m) for m in mol_list]
    nfps = len(fp_list)
    
    print(f'Building sparse neighbor lists for {nfps} molecules...')
    
    # Build sparse neighbor lists (only store pairs within cutoff)
    neighbors = defaultdict(set)
    similarity_threshold = 1 - cutoff
    
    # Process in batches to control memory
    for i in trange(0, nfps, batch_size):
        batch_end = min(i + batch_size, nfps)
        print(f'  Processing batch {i}-{batch_end}...')
        
        for j in range(i, batch_end):
            # Compare molecule j against all molecules before it
            if j > 0:
                sims = DataStructs.BulkTanimotoSimilarity(fp_list[j], fp_list[:j])
                for k, sim in enumerate(sims):
                    if sim >= similarity_threshold:
                        neighbors[j].add(k)
                        neighbors[k].add(j)
    
    print('Clustering using sparse neighbor data...')
    
    # Butina algorithm on sparse data
    unclustered = set(range(nfps))
    cluster_id_list = [0] * nfps
    cluster_idx = 0
    
    while unclustered:
        # Find molecule with most unclustered neighbors
        best_center = max(unclustered, 
                          key=lambda x: len(neighbors[x] & unclustered))
        
        cluster_idx += 1
        
        # Assign center and its neighbors to this cluster
        cluster_members = (neighbors[best_center] & unclustered) | {best_center}
        for member in cluster_members:
            cluster_id_list[member] = cluster_idx
            unclustered.discard(member)
    
    return cluster_id_list

import pandas as pd
import numpy as np
import os
import tempfile
from collections import defaultdict
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
import gc

def sparse_butina_cluster(fp_list, cutoff=0.35, batch_size=5000):
    """In-memory sparse Butina clustering."""
    nfps = len(fp_list)
    similarity_threshold = 1 - cutoff
    
    print(f'[In-Memory] Building sparse neighbor lists for {nfps} molecules...')
    
    neighbors = defaultdict(set)
    
    for i in trange(1, nfps):
        sims = DataStructs.BulkTanimotoSimilarity(fp_list[i], fp_list[:i])
        for j, sim in enumerate(sims):
            if sim >= similarity_threshold:
                neighbors[i].add(j)
                neighbors[j].add(i)
        
        if i % batch_size == 0:
            print(f'  Processed {i}/{nfps} molecules')
    
    return _cluster_from_neighbors(neighbors, nfps)


def disk_sparse_butina_cluster(fp_list, cutoff=0.35, batch_size=5000, temp_dir=None):
    """Disk-backed sparse Butina clustering."""
    nfps = len(fp_list)
    similarity_threshold = 1 - cutoff
    
    if temp_dir is None:
        temp_dir = tempfile.gettempdir()
    temp_file = os.path.join(temp_dir, 'neighbor_pairs.bin')
    
    print(f'[Disk-Backed] Computing similarities, writing to {temp_file}...')
    
    # Phase 1: Write pairs to disk
    pair_count = 0
    with open(temp_file, 'wb') as f:
        for i in trange(1, nfps):
            sims = DataStructs.BulkTanimotoSimilarity(fp_list[i], fp_list[:i])
            
            for j, sim in enumerate(sims):
                if sim >= similarity_threshold:
                    f.write(np.array([i, j], dtype=np.uint32).tobytes())
                    pair_count += 1
            
            if i % batch_size == 0:
                print(f'  Processed {i}/{nfps} molecules, {pair_count:,} pairs written')
    
    print(f'Total pairs: {pair_count:,}, File size: {os.path.getsize(temp_file) / 1e6:.1f} MB')
    
    # Phase 2: Read pairs back into neighbor sets
    print('Reading neighbor pairs from disk...')
    neighbors = defaultdict(set)
    
    with open(temp_file, 'rb') as f:
        while True:
            data = f.read(8)
            if not data:
                break
            i, j = np.frombuffer(data, dtype=np.uint32)
            neighbors[i].add(j)
            neighbors[j].add(i)
    
    os.remove(temp_file)
    print('Temp file removed.')
    
    return _cluster_from_neighbors(neighbors, nfps)


def _cluster_from_neighbors(neighbors, nfps):
    """Shared Butina clustering logic using neighbor sets."""
    print('Clustering...')
    unclustered = set(range(nfps))
    cluster_id_list = [0] * nfps
    cluster_idx = 0
    
    while unclustered:
        best_center = max(unclustered, 
                          key=lambda x: len(neighbors[x] & unclustered))
        
        cluster_idx += 1
        cluster_members = (neighbors[best_center] & unclustered) | {best_center}
        
        for member in cluster_members:
            cluster_id_list[member] = cluster_idx
            unclustered.discard(member)
        
        if cluster_idx % 10000 == 0:
            print(f'  {cluster_idx} clusters, {len(unclustered)} remaining')
    
    print(f'Complete: {cluster_idx} clusters')
    return cluster_id_list


def butina_cluster_adaptive(dataframe, smiles_col='PUBCHEM_EXT_DATASOURCE_SMILES', 
                            cutoff=0.35, batch_size=5000, temp_dir=None):
    """
    Adaptive Butina clustering: tries in-memory first, falls back to disk if OOM.
    """
    
    # Generate fingerprints (required for both methods)
    print('Generating fingerprints...')
    mol_list = [Chem.MolFromSmiles(smi) for smi in dataframe[smiles_col].values]
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
    fp_list = [generator.GetFingerprint(m) for m in mol_list]
    
    print(f'Generated {len(fp_list)} fingerprints')
    
    # Try in-memory first
    try:
        print('\n=== Attempting in-memory sparse clustering ===')
        cluster_ids = sparse_butina_cluster(fp_list, cutoff, batch_size)
        print('In-memory clustering succeeded!')
        return cluster_ids
        
    except MemoryError:
        print('\n!!! MemoryError caught - switching to disk-backed method !!!\n')
        
        # Force garbage collection to free memory from failed attempt
        gc.collect()
        
        cluster_ids = disk_sparse_butina_cluster(fp_list, cutoff, batch_size, temp_dir)
        print('Disk-backed clustering succeeded!')
        return cluster_ids
    

def butina_cluster_smart(dataframe, smiles_col='PUBCHEM_EXT_DATASOURCE_SMILES',
                         cutoff=0.35, batch_size=5000, temp_dir=None,
                         safety_factor=0.7):
    """Choose method based on available memory."""
    
    n = len(dataframe)
    
    # Rough estimate: ~100 bytes per neighbor pair in Python sets
    # Assume 1-5% of pairs qualify at 0.35 cutoff
    estimated_pairs = (n * (n - 1) / 2) * 0.03  # 3% estimate
    estimated_memory_gb = (estimated_pairs * 100) / 1e9
    
    available_memory_gb = psutil.virtual_memory().available / 1e9
    
    print(f'Estimated memory need: ~{estimated_memory_gb:.1f} GB')
    print(f'Available memory: {available_memory_gb:.1f} GB')
    
    # Generate fingerprints first
    print('Generating fingerprints...')
    mol_list = [Chem.MolFromSmiles(smi) for smi in dataframe[smiles_col].values]
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
    fp_list = [generator.GetFingerprint(m) for m in mol_list]
    
    if estimated_memory_gb < available_memory_gb * safety_factor:
        print('\n=== Using in-memory method ===')
        try:
            return sparse_butina_cluster(fp_list, cutoff, batch_size)
        except MemoryError:
            gc.collect()
            print('\n!!! Estimate was wrong, falling back to disk !!!\n')
            return disk_sparse_butina_cluster(fp_list, cutoff, batch_size, temp_dir)
    else:
        print('\n=== Using disk-backed method (preemptive) ===')
        return disk_sparse_butina_cluster(fp_list, cutoff, batch_size, temp_dir)

## python bt_cluster_aids.py --filename ../data/fp_assays/AID_881.csv --training_file ../data/fp_assays/FDA_AID_881.csv
## python bt_cluster_aids.py --directory ../data/assays/assays/ --training_directory ../data/assays/fda/ --output_dir ../data/bt_clusters/ --cutoff 0.65

# python bt_cluster_aids.py --directory ../data/assays/assays/ --training_directory ../data/assays/fda/ --output_dir ../data/bt_clusters/ --cutoff 0.65

# python bt_cluster_aids.py --directory ../data/original_aids_lifechem/assays/ --training_directory ../data/original_aids_lifechem/FDA/ --output_dir ../data/bt_clusters/ --cutoff 0.4
# python bt_cluster_aids.py --directory ../data/extra_assays/fp_assays/ --training_directory ../data/extra_assays/fp_assays/ --output_dir ../data/extra_assays/bt_clusters/ --cutoff 0.4
if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--filename', type=str)
    parser.add_argument('--training_file', type=str)

    parser.add_argument('--directory', type=str, default=None)
    parser.add_argument('--training_directory', type=str, default=None)
    parser.add_argument('--output_directory', type=str, default=os.getcwd())

    parser.add_argument('--cutoff', type=float, default=0.35)

    args = parser.parse_args()

    filename = args.filename
    training_file = args.training_file

    directory = args.directory
    output_dir = args.output_directory
    training_dir = args.training_directory

    bt_cutoff = args.cutoff

    temp_dir = f'{os.getcwd()}/temp_bt_clusters/'
    os.makedirs(temp_dir, exist_ok=True)

    if(directory != None):

        for file in os.listdir(directory):

            training_file = f'FDA_{file}'
        
            if('../' in file):
                aid = file.split('/')[-1].split('.')[0]
            else:
                aid = file.split('.')[0]

            print('#######################')
            print(f'Clustering {aid}...')
            print('#######################')

            output_directory = f'{output_dir}/cutoff_{bt_cutoff}/'

            os.makedirs(output_directory, exist_ok=True)
            if(training_file != None):
                dataset = pd.read_csv(os.path.join(directory, file), header=0)
                training_dataset = pd.read_csv(os.path.join(training_dir, training_file), header=0)
                dataset['Training'] = False
                training_dataset['Training'] = True
                combined_dataset = pd.concat([dataset, training_dataset], ignore_index=True)#[:2500]
            else:
                combined_dataset = pd.read_csv(os.path.join(directory, file), header=0)
                dataset['Training'] = False

            #combined_dataset['Cluster'] = batched_butina_cluster(combined_dataset)
            combined_dataset['Cluster'] = butina_cluster_smart(combined_dataset, temp_dir=temp_dir, cutoff=bt_cutoff)
            
            print('Outputting clustered dataset... ')
            combined_dataset.to_csv(f'{output_directory}/{aid}.csv', index=False)


    else:
        if('../' in filename):
            aid = filename.split('/')[-1].split('.')[0]
        else:
            aid = filename.split('.')[0]

        output_directory = f'bt_clusters_{aid}/'

        os.makedirs(output_directory, exist_ok=True)

        if(training_file != None):
            dataset = pd.read_csv(filename, header=0)
            training_dataset = pd.read_csv(training_file, header=0)

            combined_dataset = pd.concat([dataset, training_dataset], ignore_index=True)#[:2500]

        else:
            combined_dataset = pd.read_csv(filename, header=0)

        #combined_dataset['Cluster'] = butina_cluster(combined_dataset)
        #combined_dataset['Cluster'] = batched_butina_cluster(combined_dataset)
        combined_dataset['Cluster'] = butina_cluster_smart(combined_dataset, temp_dir=temp_dir, cutoff=bt_cutoff)
        
        print('Outputting clustered dataset... ')
        combined_dataset.to_csv(f'{output_directory}/{aid}.csv', index=False)

        