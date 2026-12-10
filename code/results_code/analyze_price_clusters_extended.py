'''

THe code used to analyze the distribution of the prices for the clustered data. Used to see the similarity and correlation between different modes of actives and across clusters.

USAGE:

    python analyze_price_clusters_extended.py --directory DATA-DIRECTORY --output_directory OUTPUT-DIRECTORY
'''

import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import seaborn as sns
from collections import Counter
import math
import sys
import argparse
from pandas.errors import DtypeWarning
import warnings
from scipy.stats import entropy

# Try to import UMAP, fall back to PCA if not available
try:
    from umap import UMAP
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False
    print("UMAP not available, will use PCA instead. Install with: pip install umap-learn")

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


def calculate_average_pairwise_similarity(fingerprints, max_samples=500):
    """
    Calculate the average pairwise Tanimoto similarity for a set of fingerprints.
    
    Parameters:
    -----------
    fingerprints : np.ndarray
        Array of shape (n_samples, n_features) containing fingerprint vectors
    max_samples : int
        Maximum number of samples to use (for computational efficiency)
    
    Returns:
    --------
    float : Average pairwise Tanimoto similarity (excluding self-comparisons)
    """
    if fingerprints.shape[0] < 2:
        return np.nan  # Need at least 2 molecules to compute pairwise similarity
    
    # Subsample if too many molecules (for computational efficiency)
    if fingerprints.shape[0] > max_samples:
        indices = np.random.choice(fingerprints.shape[0], max_samples, replace=False)
        fingerprints = fingerprints[indices]
    
    # Compute all pairwise similarities
    similarities = tanimoto_similarity(fingerprints, fingerprints)
    
    # Reshape to matrix form
    n = fingerprints.shape[0]
    sim_matrix = similarities.reshape(n, n)
    
    # Get upper triangle indices (excluding diagonal - self-comparisons)
    upper_tri_indices = np.triu_indices(n, k=1)
    pairwise_sims = sim_matrix[upper_tri_indices]
    
    return np.mean(pairwise_sims)


def calculate_overall_tanimoto_similarity(fingerprints, max_samples=1000, random_state=42):
    """
    Calculate the overall average pairwise Tanimoto similarity for an entire dataset.
    
    Parameters:
    -----------
    fingerprints : np.ndarray
        Array of shape (n_samples, n_features) containing fingerprint vectors
    max_samples : int
        Maximum number of samples to use (for computational efficiency on large datasets)
    random_state : int
        Random seed for reproducibility when subsampling
    
    Returns:
    --------
    dict : Dictionary containing mean, std, min, max, and n_samples used
    """
    if fingerprints.shape[0] < 2:
        return {
            'mean': np.nan,
            'std': np.nan,
            'min': np.nan,
            'max': np.nan,
            'n_samples': fingerprints.shape[0],
            'n_pairs': 0,
            'subsampled': False
        }
    
    np.random.seed(random_state)
    subsampled = False
    
    # Subsample if too many molecules (for computational efficiency)
    if fingerprints.shape[0] > max_samples:
        indices = np.random.choice(fingerprints.shape[0], max_samples, replace=False)
        fingerprints = fingerprints[indices]
        subsampled = True
    
    n = fingerprints.shape[0]
    n_pairs = n * (n - 1) // 2
    
    # Compute all pairwise similarities
    similarities = tanimoto_similarity(fingerprints, fingerprints)
    
    # Reshape to matrix form
    sim_matrix = similarities.reshape(n, n)
    
    # Get upper triangle indices (excluding diagonal - self-comparisons)
    upper_tri_indices = np.triu_indices(n, k=1)
    pairwise_sims = sim_matrix[upper_tri_indices]
    
    return {
        'mean': np.mean(pairwise_sims),
        'std': np.std(pairwise_sims),
        'min': np.min(pairwise_sims),
        'max': np.max(pairwise_sims),
        'n_samples': n,
        'n_pairs': n_pairs,
        'subsampled': subsampled
    }


def compute_cluster_distribution(dataset, cluster_col='Cluster', n_clusters=100):
    """
    Compute the distribution of data points across clusters.
    
    Returns:
    --------
    dict : Dictionary with cluster IDs as keys and counts as values
    """
    cluster_counts = dataset[cluster_col].value_counts().to_dict()
    # Fill in missing clusters with 0
    for i in range(n_clusters):
        if i not in cluster_counts:
            cluster_counts[i] = 0
    return cluster_counts


def compute_cluster_density_metrics(subset_distribution, full_distribution, n_clusters):
    """
    Compute metrics describing how spread out or concentrated the subset is across clusters.
    
    Parameters:
    -----------
    subset_distribution : dict
        Cluster distribution of the subset (e.g., low_actives)
    full_distribution : dict
        Cluster distribution of the full dataset
    n_clusters : int
        Total number of clusters
    
    Returns:
    --------
    dict : Dictionary containing various density metrics
    """
    # Convert to arrays
    subset_counts = np.array([subset_distribution.get(i, 0) for i in range(n_clusters)])
    full_counts = np.array([full_distribution.get(i, 0) for i in range(n_clusters)])
    
    # Number of clusters occupied
    n_occupied = np.sum(subset_counts > 0)
    
    # Normalize to get probability distributions
    subset_probs = subset_counts / (subset_counts.sum() + 1e-10)
    full_probs = full_counts / (full_counts.sum() + 1e-10)
    
    # Entropy (higher = more spread out, max = log(n_clusters))
    subset_entropy = entropy(subset_probs + 1e-10)
    max_entropy = np.log(n_clusters)
    normalized_entropy = subset_entropy / max_entropy  # 0-1 scale
    
    # Gini coefficient (higher = more concentrated)
    sorted_probs = np.sort(subset_probs)
    n = len(sorted_probs)
    cumulative = np.cumsum(sorted_probs)
    gini = (2 * np.sum((np.arange(1, n + 1) * sorted_probs))) / (n * np.sum(sorted_probs) + 1e-10) - (n + 1) / n
    
    # KL divergence from full dataset distribution (lower = more similar to full dataset)
    kl_div = entropy(subset_probs + 1e-10, full_probs + 1e-10)
    
    # Top-k concentration (what fraction of points are in top k clusters)
    top_5_concentration = np.sum(np.sort(subset_counts)[-5:]) / (subset_counts.sum() + 1e-10)
    top_10_concentration = np.sum(np.sort(subset_counts)[-10:]) / (subset_counts.sum() + 1e-10)
    
    return {
        'n_clusters_occupied': n_occupied,
        'n_clusters_total': n_clusters,
        'coverage_ratio': n_occupied / n_clusters,
        'entropy': subset_entropy,
        'normalized_entropy': normalized_entropy,
        'gini_coefficient': gini,
        'kl_divergence_from_full': kl_div,
        'top_5_concentration': top_5_concentration,
        'top_10_concentration': top_10_concentration
    }


def compute_active_percentage_per_cluster(full_dataset, active_dataset, cluster_col='Cluster', n_clusters=100):
    """
    Compute the percentage of each cluster that consists of active molecules.
    
    Returns:
    --------
    dict : Dictionary with cluster IDs as keys and active percentages as values
    """
    full_counts = full_dataset[cluster_col].value_counts().to_dict()
    active_counts = active_dataset[cluster_col].value_counts().to_dict()
    
    percentages = {}
    for i in range(n_clusters):
        full_count = full_counts.get(i, 0)
        active_count = active_counts.get(i, 0)
        if full_count > 0:
            percentages[i] = (active_count / full_count) * 100
        else:
            percentages[i] = 0.0
    
    return percentages


def compute_tanimoto_per_cluster(dataset, cluster_col='Cluster', n_clusters=100, max_samples_per_cluster=100):
    """
    Compute average pairwise Tanimoto similarity for each cluster.
    
    Returns:
    --------
    dict : Dictionary with cluster IDs as keys and average Tanimoto similarities as values
    """
    similarities = {}
    for cluster_id in range(n_clusters):
        cluster_data = dataset[dataset[cluster_col] == cluster_id]
        if len(cluster_data) >= 2:
            fps = cluster_data[FINGERPRINT_COLS].values
            similarities[cluster_id] = calculate_average_pairwise_similarity(fps, max_samples=max_samples_per_cluster)
        else:
            similarities[cluster_id] = np.nan
    
    return similarities


def get_2d_embedding(fingerprints, method='umap', random_state=42):
    """
    Compute 2D embedding of fingerprints using UMAP or PCA.
    
    Parameters:
    -----------
    fingerprints : np.ndarray
        Array of shape (n_samples, n_features)
    method : str
        'umap' or 'pca'
    random_state : int
        Random seed for reproducibility
    
    Returns:
    --------
    np.ndarray : 2D embedding of shape (n_samples, 2)
    """
    if method == 'umap' and UMAP_AVAILABLE:
        reducer = UMAP(n_components=2, random_state=random_state, n_neighbors=15, min_dist=0.1, metric='jaccard')
        embedding = reducer.fit_transform(fingerprints)
    else:
        if method == 'umap' and not UMAP_AVAILABLE:
            print("UMAP not available, falling back to PCA")
        reducer = PCA(n_components=2, random_state=random_state)
        embedding = reducer.fit_transform(fingerprints)
    
    return embedding


def plot_cluster_scatter(embedding, clusters, title, output_path, figsize=(12, 10), 
                         highlight_clusters=None, show_legend=True, alpha=0.6, s=20):
    """
    Create a scatter plot of the 2D embedding colored by cluster.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    unique_clusters = np.unique(clusters)
    n_clusters = len(unique_clusters)
    
    # Use a colormap with enough distinct colors
    cmap = plt.cm.get_cmap('tab20', min(20, n_clusters))
    colors = [cmap(i % 20) for i in range(n_clusters)]
    
    scatter = ax.scatter(embedding[:, 0], embedding[:, 1], c=clusters, cmap='tab20', 
                         alpha=alpha, s=s, edgecolors='none')
    
    ax.set_xlabel('Dimension 1', fontsize=12)
    ax.set_ylabel('Dimension 2', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    if show_legend and n_clusters <= 20:
        legend = ax.legend(*scatter.legend_elements(), title="Clusters", 
                           loc='center left', bbox_to_anchor=(1, 0.5))
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_low_high_comparison(low_embedding, low_clusters, high_embedding, high_clusters,
                             title, output_path, figsize=(14, 6)):
    """
    Create side-by-side scatter plots comparing low and high actives.
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Low actives
    scatter1 = axes[0].scatter(low_embedding[:, 0], low_embedding[:, 1], c=low_clusters, 
                                cmap='tab20', alpha=0.7, s=30, edgecolors='none')
    axes[0].set_xlabel('Dimension 1', fontsize=11)
    axes[0].set_ylabel('Dimension 2', fontsize=11)
    axes[0].set_title(f'Low Price Actives (≤$500)\nn={len(low_clusters)}', fontsize=12, fontweight='bold')
    
    # High actives
    scatter2 = axes[1].scatter(high_embedding[:, 0], high_embedding[:, 1], c=high_clusters, 
                                cmap='tab20', alpha=0.7, s=30, edgecolors='none')
    axes[1].set_xlabel('Dimension 1', fontsize=11)
    axes[1].set_ylabel('Dimension 2', fontsize=11)
    axes[1].set_title(f'High Price Actives (>$500)\nn={len(high_clusters)}', fontsize=12, fontweight='bold')
    
    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_combined_actives(full_embedding, full_dataset, low_indices, high_indices,
                          title, output_path, figsize=(12, 10)):
    """
    Create a single plot showing both low and high actives on the same embedding.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot all points in gray first (background)
    all_indices = set(range(len(full_embedding)))
    active_indices = set(low_indices) | set(high_indices)
    inactive_indices = list(all_indices - active_indices)
    
    ax.scatter(full_embedding[inactive_indices, 0], full_embedding[inactive_indices, 1], 
               c='lightgray', alpha=0.3, s=10, label='Inactive/Background', edgecolors='none')
    
    # Plot low actives
    ax.scatter(full_embedding[low_indices, 0], full_embedding[low_indices, 1], 
               c='blue', alpha=0.7, s=40, label=f'Low Price Actives (n={len(low_indices)})', 
               edgecolors='white', linewidths=0.5)
    
    # Plot high actives
    ax.scatter(full_embedding[high_indices, 0], full_embedding[high_indices, 1], 
               c='red', alpha=0.7, s=40, label=f'High Price Actives (n={len(high_indices)})', 
               edgecolors='white', linewidths=0.5)
    
    ax.set_xlabel('Dimension 1', fontsize=12)
    ax.set_ylabel('Dimension 2', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_cluster_distribution_comparison(low_dist, high_dist, full_dist, n_clusters, 
                                          title, output_path, figsize=(14, 8)):
    """
    Plot bar chart comparing cluster distributions of low vs high actives.
    """
    fig, axes = plt.subplots(2, 1, figsize=figsize)
    
    clusters = list(range(n_clusters))
    low_counts = [low_dist.get(i, 0) for i in clusters]
    high_counts = [high_dist.get(i, 0) for i in clusters]
    full_counts = [full_dist.get(i, 0) for i in clusters]
    
    # Normalize to percentages
    low_pct = np.array(low_counts) / (sum(low_counts) + 1e-10) * 100
    high_pct = np.array(high_counts) / (sum(high_counts) + 1e-10) * 100
    full_pct = np.array(full_counts) / (sum(full_counts) + 1e-10) * 100
    
    # Sort clusters by full dataset frequency for better visualization
    sorted_indices = np.argsort(full_pct)[::-1]
    
    # Top 30 clusters for readability
    top_n = min(30, n_clusters)
    top_indices = sorted_indices[:top_n]
    
    x = np.arange(top_n)
    width = 0.35
    
    # Plot 1: Absolute counts
    axes[0].bar(x - width/2, [low_counts[i] for i in top_indices], width, label='Low Price', color='blue', alpha=0.7)
    axes[0].bar(x + width/2, [high_counts[i] for i in top_indices], width, label='High Price', color='red', alpha=0.7)
    axes[0].set_xlabel('Cluster ID (sorted by full dataset frequency)', fontsize=11)
    axes[0].set_ylabel('Count', fontsize=11)
    axes[0].set_title('Absolute Counts per Cluster (Top 30)', fontsize=12, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([str(i) for i in top_indices], rotation=45, ha='right', fontsize=8)
    axes[0].legend()
    
    # Plot 2: Percentages
    axes[1].bar(x - width/2, [low_pct[i] for i in top_indices], width, label='Low Price', color='blue', alpha=0.7)
    axes[1].bar(x + width/2, [high_pct[i] for i in top_indices], width, label='High Price', color='red', alpha=0.7)
    axes[1].plot(x, [full_pct[i] for i in top_indices], 'k--', marker='o', markersize=4, label='Full Dataset', alpha=0.7)
    axes[1].set_xlabel('Cluster ID (sorted by full dataset frequency)', fontsize=11)
    axes[1].set_ylabel('Percentage (%)', fontsize=11)
    axes[1].set_title('Distribution Percentage per Cluster (Top 30)', fontsize=12, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([str(i) for i in top_indices], rotation=45, ha='right', fontsize=8)
    axes[1].legend()
    
    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_active_percentage_heatmap(low_pct, high_pct, n_clusters, title, output_path, figsize=(16, 6)):
    """
    Plot heatmap showing percentage of actives in each cluster.
    """
    # Reshape for heatmap (10 rows x n_clusters/10 cols)
    n_cols = 10
    n_rows = int(np.ceil(n_clusters / n_cols))
    
    low_matrix = np.zeros((n_rows, n_cols))
    high_matrix = np.zeros((n_rows, n_cols))
    
    for i in range(n_clusters):
        row = i // n_cols
        col = i % n_cols
        low_matrix[row, col] = low_pct.get(i, 0)
        high_matrix[row, col] = high_pct.get(i, 0)
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Low actives heatmap
    im1 = axes[0].imshow(low_matrix, cmap='Blues', aspect='auto')
    axes[0].set_title('Low Price Actives % per Cluster', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Cluster ID (mod 10)')
    axes[0].set_ylabel('Cluster ID (// 10)')
    plt.colorbar(im1, ax=axes[0], label='Active %')
    
    # High actives heatmap
    im2 = axes[1].imshow(high_matrix, cmap='Reds', aspect='auto')
    axes[1].set_title('High Price Actives % per Cluster', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Cluster ID (mod 10)')
    axes[1].set_ylabel('Cluster ID (// 10)')
    plt.colorbar(im2, ax=axes[1], label='Active %')
    
    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_tanimoto_comparison(full_tan, low_tan, high_tan, 
                              full_overall_tan, low_overall_tan, high_overall_tan,
                              n_clusters, title, output_path, figsize=(14, 10)):
    """
    Plot Tanimoto similarity scores comparison across clusters.
    Includes horizontal lines for overall (non-cluster) Tanimoto similarity.
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    # Prepare data
    clusters_with_data = [i for i in range(n_clusters) if not np.isnan(full_tan.get(i, np.nan))]
    full_values = [full_tan.get(i, np.nan) for i in clusters_with_data]
    low_values = [low_tan.get(i, np.nan) for i in clusters_with_data]
    high_values = [high_tan.get(i, np.nan) for i in clusters_with_data]
    
    # Plot 1: Full dataset Tanimoto per cluster (bar)
    axes[0, 0].bar(range(len(clusters_with_data)), full_values, color='gray', alpha=0.7)
    axes[0, 0].set_xlabel('Cluster Index', fontsize=10)
    axes[0, 0].set_ylabel('Avg Tanimoto Similarity', fontsize=10)
    axes[0, 0].set_title('Full Dataset - Per Cluster', fontsize=11, fontweight='bold')
    axes[0, 0].axhline(y=np.nanmean(full_values), color='red', linestyle='--', 
                       label=f'Cluster Mean: {np.nanmean(full_values):.3f}')
    axes[0, 0].axhline(y=full_overall_tan['mean'], color='darkgreen', linestyle='-', linewidth=2,
                       label=f'Overall Mean: {full_overall_tan["mean"]:.3f}')
    axes[0, 0].legend(fontsize=8)
    
    # Plot 2: Distribution comparison (histogram)
    axes[0, 1].hist([v for v in full_values if not np.isnan(v)], bins=20, alpha=0.5, label='Full', color='gray')
    axes[0, 1].hist([v for v in low_values if not np.isnan(v)], bins=20, alpha=0.5, label='Low', color='blue')
    axes[0, 1].hist([v for v in high_values if not np.isnan(v)], bins=20, alpha=0.5, label='High', color='red')
    # Add vertical lines for overall Tanimoto
    axes[0, 1].axvline(x=full_overall_tan['mean'], color='darkgray', linestyle='-', linewidth=2,
                       label=f'Full Overall: {full_overall_tan["mean"]:.3f}')
    axes[0, 1].axvline(x=low_overall_tan['mean'], color='darkblue', linestyle='-', linewidth=2,
                       label=f'Low Overall: {low_overall_tan["mean"]:.3f}')
    axes[0, 1].axvline(x=high_overall_tan['mean'], color='darkred', linestyle='-', linewidth=2,
                       label=f'High Overall: {high_overall_tan["mean"]:.3f}')
    axes[0, 1].set_xlabel('Avg Tanimoto Similarity', fontsize=10)
    axes[0, 1].set_ylabel('Count', fontsize=10)
    axes[0, 1].set_title('Distribution of Cluster Similarities', fontsize=11, fontweight='bold')
    axes[0, 1].legend(fontsize=7, loc='upper right')
    
    # Plot 3: Low actives per cluster
    valid_low = [(i, v) for i, v in enumerate(low_values) if not np.isnan(v)]
    if valid_low:
        axes[1, 0].bar([x[0] for x in valid_low], [x[1] for x in valid_low], color='blue', alpha=0.7)
        axes[1, 0].axhline(y=np.nanmean(low_values), color='red', linestyle='--', 
                          label=f'Cluster Mean: {np.nanmean(low_values):.3f}')
        axes[1, 0].axhline(y=low_overall_tan['mean'], color='darkgreen', linestyle='-', linewidth=2,
                          label=f'Overall Mean: {low_overall_tan["mean"]:.3f}')
        axes[1, 0].legend(fontsize=8)
    axes[1, 0].set_xlabel('Cluster Index', fontsize=10)
    axes[1, 0].set_ylabel('Avg Tanimoto Similarity', fontsize=10)
    axes[1, 0].set_title('Low Price Actives - Per Cluster', fontsize=11, fontweight='bold')
    
    # Plot 4: High actives per cluster
    valid_high = [(i, v) for i, v in enumerate(high_values) if not np.isnan(v)]
    if valid_high:
        axes[1, 1].bar([x[0] for x in valid_high], [x[1] for x in valid_high], color='red', alpha=0.7)
        axes[1, 1].axhline(y=np.nanmean(high_values), color='blue', linestyle='--', 
                          label=f'Cluster Mean: {np.nanmean(high_values):.3f}')
        axes[1, 1].axhline(y=high_overall_tan['mean'], color='darkgreen', linestyle='-', linewidth=2,
                          label=f'Overall Mean: {high_overall_tan["mean"]:.3f}')
        axes[1, 1].legend(fontsize=8)
    axes[1, 1].set_xlabel('Cluster Index', fontsize=10)
    axes[1, 1].set_ylabel('Avg Tanimoto Similarity', fontsize=10)
    axes[1, 1].set_title('High Price Actives - Per Cluster', fontsize=11, fontweight='bold')
    
    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def create_summary_report(aid_no, low_density, high_density, low_active_pct, high_active_pct,
                          full_tan, low_tan, high_tan, 
                          full_overall_tan, low_overall_tan, high_overall_tan,
                          n_low, n_high, n_full, output_path):
    """
    Create a text summary report of all metrics.
    """
    with open(output_path, 'w') as f:
        f.write(f"=" * 80 + "\n")
        f.write(f"CLUSTER ANALYSIS SUMMARY REPORT - {aid_no}\n")
        f.write(f"=" * 80 + "\n\n")
        
        f.write(f"DATASET SIZES\n")
        f.write(f"-" * 40 + "\n")
        f.write(f"Full dataset:        {n_full:,} molecules\n")
        f.write(f"Low price actives:   {n_low:,} molecules\n")
        f.write(f"High price actives:  {n_high:,} molecules\n\n")
        
        f.write(f"CLUSTER DENSITY METRICS - LOW PRICE ACTIVES\n")
        f.write(f"-" * 40 + "\n")
        f.write(f"Clusters occupied:     {low_density['n_clusters_occupied']} / {low_density['n_clusters_total']}\n")
        f.write(f"Coverage ratio:        {low_density['coverage_ratio']:.3f}\n")
        f.write(f"Normalized entropy:    {low_density['normalized_entropy']:.3f} (1.0 = uniform spread)\n")
        f.write(f"Gini coefficient:      {low_density['gini_coefficient']:.3f} (higher = more concentrated)\n")
        f.write(f"KL divergence:         {low_density['kl_divergence_from_full']:.3f} (lower = similar to full)\n")
        f.write(f"Top 5 concentration:   {low_density['top_5_concentration']*100:.1f}%\n")
        f.write(f"Top 10 concentration:  {low_density['top_10_concentration']*100:.1f}%\n\n")
        
        f.write(f"CLUSTER DENSITY METRICS - HIGH PRICE ACTIVES\n")
        f.write(f"-" * 40 + "\n")
        f.write(f"Clusters occupied:     {high_density['n_clusters_occupied']} / {high_density['n_clusters_total']}\n")
        f.write(f"Coverage ratio:        {high_density['coverage_ratio']:.3f}\n")
        f.write(f"Normalized entropy:    {high_density['normalized_entropy']:.3f} (1.0 = uniform spread)\n")
        f.write(f"Gini coefficient:      {high_density['gini_coefficient']:.3f} (higher = more concentrated)\n")
        f.write(f"KL divergence:         {high_density['kl_divergence_from_full']:.3f} (lower = similar to full)\n")
        f.write(f"Top 5 concentration:   {high_density['top_5_concentration']*100:.1f}%\n")
        f.write(f"Top 10 concentration:  {high_density['top_10_concentration']*100:.1f}%\n\n")
        
        f.write(f"ACTIVE PERCENTAGE PER CLUSTER (Top 10 by Low Price Active %)\n")
        f.write(f"-" * 40 + "\n")
        sorted_low = sorted(low_active_pct.items(), key=lambda x: x[1], reverse=True)[:10]
        f.write(f"{'Cluster':<10} {'Low %':<12} {'High %':<12}\n")
        for cluster_id, low_pct in sorted_low:
            high_pct = high_active_pct.get(cluster_id, 0)
            f.write(f"{cluster_id:<10} {low_pct:<12.2f} {high_pct:<12.2f}\n")
        f.write("\n")
        
        f.write(f"ACTIVE PERCENTAGE PER CLUSTER (Top 10 by High Price Active %)\n")
        f.write(f"-" * 40 + "\n")
        sorted_high = sorted(high_active_pct.items(), key=lambda x: x[1], reverse=True)[:10]
        f.write(f"{'Cluster':<10} {'Low %':<12} {'High %':<12}\n")
        for cluster_id, high_pct in sorted_high:
            low_pct = low_active_pct.get(cluster_id, 0)
            f.write(f"{cluster_id:<10} {low_pct:<12.2f} {high_pct:<12.2f}\n")
        f.write("\n")
        
        f.write(f"OVERALL TANIMOTO SIMILARITY (ENTIRE DATASET)\n")
        f.write(f"-" * 40 + "\n")
        f.write(f"This measures the average pairwise similarity across ALL molecules\n")
        f.write(f"in each dataset (not per-cluster). Higher = more similar molecules.\n\n")
        f.write(f"{'Dataset':<20} {'Mean':<10} {'Std':<10} {'Min':<10} {'Max':<10} {'Samples':<10} {'Subsampled':<10}\n")
        f.write(f"{'Full':<20} {full_overall_tan['mean']:<10.4f} {full_overall_tan['std']:<10.4f} {full_overall_tan['min']:<10.4f} {full_overall_tan['max']:<10.4f} {full_overall_tan['n_samples']:<10} {'Yes' if full_overall_tan['subsampled'] else 'No':<10}\n")
        f.write(f"{'Low Price Actives':<20} {low_overall_tan['mean']:<10.4f} {low_overall_tan['std']:<10.4f} {low_overall_tan['min']:<10.4f} {low_overall_tan['max']:<10.4f} {low_overall_tan['n_samples']:<10} {'Yes' if low_overall_tan['subsampled'] else 'No':<10}\n")
        f.write(f"{'High Price Actives':<20} {high_overall_tan['mean']:<10.4f} {high_overall_tan['std']:<10.4f} {high_overall_tan['min']:<10.4f} {high_overall_tan['max']:<10.4f} {high_overall_tan['n_samples']:<10} {'Yes' if high_overall_tan['subsampled'] else 'No':<10}\n")
        f.write("\n")
        
        f.write(f"TANIMOTO SIMILARITY PER CLUSTER (Summary Statistics)\n")
        f.write(f"-" * 40 + "\n")
        f.write(f"This measures average pairwise similarity WITHIN each cluster.\n\n")
        full_tan_vals = [v for v in full_tan.values() if not np.isnan(v)]
        low_tan_vals = [v for v in low_tan.values() if not np.isnan(v)]
        high_tan_vals = [v for v in high_tan.values() if not np.isnan(v)]
        
        f.write(f"{'Dataset':<20} {'Mean':<10} {'Std':<10} {'Min':<10} {'Max':<10}\n")
        if full_tan_vals:
            f.write(f"{'Full':<20} {np.mean(full_tan_vals):<10.3f} {np.std(full_tan_vals):<10.3f} {np.min(full_tan_vals):<10.3f} {np.max(full_tan_vals):<10.3f}\n")
        if low_tan_vals:
            f.write(f"{'Low Price Actives':<20} {np.mean(low_tan_vals):<10.3f} {np.std(low_tan_vals):<10.3f} {np.min(low_tan_vals):<10.3f} {np.max(low_tan_vals):<10.3f}\n")
        if high_tan_vals:
            f.write(f"{'High Price Actives':<20} {np.mean(high_tan_vals):<10.3f} {np.std(high_tan_vals):<10.3f} {np.min(high_tan_vals):<10.3f} {np.max(high_tan_vals):<10.3f}\n")
        
        f.write(f"\n" + "=" * 80 + "\n")
    
    print(f"Summary report saved to: {output_path}")


def plot_summary_dashboard(low_density, high_density, full_tan, low_tan, high_tan,
                           full_overall_tan, low_overall_tan, high_overall_tan,
                           n_low, n_high, title, output_path, figsize=(16, 12)):
    """
    Create a summary dashboard with key metrics displayed visually.
    """
    fig = plt.figure(figsize=figsize)
    
    # Create grid
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)
    
    # Plot 1: Density comparison (bar chart)
    ax1 = fig.add_subplot(gs[0, 0])
    metrics = ['Coverage\nRatio', 'Normalized\nEntropy', 'Top 10\nConcentration']
    low_vals = [low_density['coverage_ratio'], low_density['normalized_entropy'], low_density['top_10_concentration']]
    high_vals = [high_density['coverage_ratio'], high_density['normalized_entropy'], high_density['top_10_concentration']]
    
    x = np.arange(len(metrics))
    width = 0.35
    ax1.bar(x - width/2, low_vals, width, label=f'Low (n={n_low})', color='blue', alpha=0.7)
    ax1.bar(x + width/2, high_vals, width, label=f'High (n={n_high})', color='red', alpha=0.7)
    ax1.set_ylabel('Value')
    ax1.set_title('Cluster Density Metrics', fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics)
    ax1.legend()
    ax1.set_ylim(0, 1.1)
    
    # Plot 2: KL Divergence and Gini comparison
    ax2 = fig.add_subplot(gs[0, 1])
    metrics2 = ['KL Divergence', 'Gini Coefficient']
    low_vals2 = [low_density['kl_divergence_from_full'], low_density['gini_coefficient']]
    high_vals2 = [high_density['kl_divergence_from_full'], high_density['gini_coefficient']]
    
    x2 = np.arange(len(metrics2))
    ax2.bar(x2 - width/2, low_vals2, width, label='Low Price', color='blue', alpha=0.7)
    ax2.bar(x2 + width/2, high_vals2, width, label='High Price', color='red', alpha=0.7)
    ax2.set_ylabel('Value')
    ax2.set_title('Distribution Divergence Metrics', fontweight='bold')
    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics2)
    ax2.legend()
    
    # Plot 3: Clusters occupied
    ax3 = fig.add_subplot(gs[0, 2])
    labels = ['Low Price', 'High Price']
    occupied = [low_density['n_clusters_occupied'], high_density['n_clusters_occupied']]
    total = low_density['n_clusters_total']
    colors = ['blue', 'red']
    
    bars = ax3.bar(labels, occupied, color=colors, alpha=0.7)
    ax3.axhline(y=total, color='gray', linestyle='--', label=f'Total clusters: {total}')
    ax3.set_ylabel('Clusters Occupied')
    ax3.set_title('Cluster Coverage', fontweight='bold')
    ax3.legend()
    
    # Add value labels on bars
    for bar, val in zip(bars, occupied):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                 str(val), ha='center', va='bottom', fontweight='bold')
    
    # Plot 4: Per-cluster Tanimoto similarity distributions (boxplot)
    ax4 = fig.add_subplot(gs[1, :2])
    full_tan_vals = [v for v in full_tan.values() if not np.isnan(v)]
    low_tan_vals = [v for v in low_tan.values() if not np.isnan(v)]
    high_tan_vals = [v for v in high_tan.values() if not np.isnan(v)]
    
    data_to_plot = []
    labels_box = []
    colors_box = []
    if full_tan_vals:
        data_to_plot.append(full_tan_vals)
        labels_box.append(f'Full\n(μ={np.mean(full_tan_vals):.3f})')
        colors_box.append('gray')
    if low_tan_vals:
        data_to_plot.append(low_tan_vals)
        labels_box.append(f'Low\n(μ={np.mean(low_tan_vals):.3f})')
        colors_box.append('blue')
    if high_tan_vals:
        data_to_plot.append(high_tan_vals)
        labels_box.append(f'High\n(μ={np.mean(high_tan_vals):.3f})')
        colors_box.append('red')
    
    if data_to_plot:
        bp = ax4.boxplot(data_to_plot, labels=labels_box, patch_artist=True)
        for patch, color in zip(bp['boxes'], colors_box):
            patch.set_facecolor(color)
            patch.set_alpha(0.5)
    ax4.set_ylabel('Avg Pairwise Tanimoto Similarity')
    ax4.set_title('Intra-Cluster Tanimoto Similarity Distribution (Per Cluster)', fontweight='bold')
    
    # Plot 5: Overall Tanimoto similarity comparison (NEW)
    ax5 = fig.add_subplot(gs[1, 2])
    overall_labels = ['Full', 'Low', 'High']
    overall_means = [full_overall_tan['mean'], low_overall_tan['mean'], high_overall_tan['mean']]
    overall_stds = [full_overall_tan['std'], low_overall_tan['std'], high_overall_tan['std']]
    overall_colors = ['gray', 'blue', 'red']
    
    bars5 = ax5.bar(overall_labels, overall_means, yerr=overall_stds, 
                    color=overall_colors, alpha=0.7, capsize=5)
    ax5.set_ylabel('Mean Tanimoto Similarity')
    ax5.set_title('Overall Dataset Similarity\n(All Pairwise Comparisons)', fontweight='bold')
    
    # Add value labels
    for bar, mean_val in zip(bars5, overall_means):
        ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                 f'{mean_val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # Plot 6: Text summary (spanning bottom row)
    ax6 = fig.add_subplot(gs[2, :])
    ax6.axis('off')
    
    summary_text = f"""
    ┌─────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
    │                                              KEY FINDINGS                                                    │
    ├─────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
    │  LOW PRICE ACTIVES (n={n_low:<6})                          │  HIGH PRICE ACTIVES (n={n_high:<6})                         │
    │  • Spread across {low_density['n_clusters_occupied']:<3} clusters                           │  • Spread across {high_density['n_clusters_occupied']:<3} clusters                          │
    │  • {'Concentrated' if low_density['normalized_entropy'] < 0.5 else 'Spread out':<12} (entropy: {low_density['normalized_entropy']:.2f})                │  • {'Concentrated' if high_density['normalized_entropy'] < 0.5 else 'Spread out':<12} (entropy: {high_density['normalized_entropy']:.2f})               │
    │  • {low_density['top_5_concentration']*100:>5.1f}% in top 5 clusters                       │  • {high_density['top_5_concentration']*100:>5.1f}% in top 5 clusters                      │
    │  • Overall Tanimoto: {low_overall_tan['mean']:.3f} ± {low_overall_tan['std']:.3f}                 │  • Overall Tanimoto: {high_overall_tan['mean']:.3f} ± {high_overall_tan['std']:.3f}                │
    ├─────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
    │  INTERPRETATION GUIDE                                                                                       │
    │  • Higher entropy = more uniform spread across clusters    • Lower KL divergence = more similar to full data│
    │  • Higher Gini = more concentrated in few clusters         • Higher Tanimoto = more structurally similar    │
    └─────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
    """
    
    ax6.text(0.5, 0.5, summary_text, transform=ax6.transAxes, fontsize=9,
             verticalalignment='center', horizontalalignment='center', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle(title, fontsize=16, fontweight='bold', y=0.98)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()




if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Analyze price-based clusters with detailed metrics and visualizations')
    parser.add_argument('--directory', action='store', dest='directory', required=False, default=None,
                        help='Directory containing input CSV files')
    parser.add_argument('--output_directory', action='store', dest='output', required=False, default=None,
                        help='Directory for output files')
    parser.add_argument('--AID', action='store', dest='AID', required=False, default='AID_0')
    parser.add_argument('--smiles_col', action='store', dest='smiles_col', required=False, 
                        default='PUBCHEM_EXT_DATASOURCE_SMILES')
    parser.add_argument('--target_col', action='store', dest='target_col', required=False, 
                        default='PUBCHEM_ACTIVITY_OUTCOME')
    parser.add_argument('--cluster_count', action='store', dest='clusters', required=False, 
                        default=100, type=int, help='Number of clusters for KMeans')
    parser.add_argument('--random_seed', action='store', dest='seed', required=False, 
                        default=0, type=int, help='Random seed for reproducibility')
    parser.add_argument('--price_threshold', action='store', dest='price_threshold', required=False,
                        default=500, type=float, help='Price threshold for splitting high/low actives')
    parser.add_argument('--embedding_method', action='store', dest='embedding', required=False,
                        default='umap', choices=['umap', 'pca'], help='Dimensionality reduction method')

    given_args = parser.parse_args()
    directory = given_args.directory
    output_dir = given_args.output

    aid_no = given_args.AID
    smiles_col = given_args.smiles_col
    target_col = given_args.target_col

    cluster_count = given_args.clusters
    seed = given_args.seed
    price_threshold = given_args.price_threshold
    embedding_method = given_args.embedding

    np.random.seed(seed)

    ### Run all the AIDs
    for file in os.listdir(directory):
        if not file.endswith('.csv'):
            continue
            
        AID_no = file.split('.')[0]

        print('=' * 60)
        print(f'Running {AID_no}')
        print('=' * 60)
        
        filename = os.path.join(directory, file)
        full_dataset = pd.read_csv(filename, header=0)
        
        print(f"Loaded {len(full_dataset)} molecules")

        aid_output = f'{output_dir}/{AID_no}/'
        os.makedirs(aid_output, exist_ok=True)
        
        # ==========================================
        # 1. CLUSTERING
        # ==========================================
        print("\n[1/7] Clustering dataset...")
        if('Cluster' in full_dataset.columns):
            print('Skipping Clustering...')
            cluster_count = len(np.unique(full_dataset['Cluster']))
            print(f'Cluster Count: {cluster_count}')
        else:
            kmeans = KMeans(n_clusters=cluster_count, random_state=seed, n_init=10).fit(
                full_dataset[FINGERPRINT_COLS].values
            )
            full_dataset['Cluster'] = kmeans.labels_
            full_dataset.to_csv(f'{aid_output}/clustered_dataset.csv', index=False)

        # Split into actives by price
        active_dataset = full_dataset[full_dataset[target_col] == 1].copy()
        low_active_dataset = active_dataset[active_dataset['priceUsd'] <= price_threshold].copy()
        high_active_dataset = active_dataset[active_dataset['priceUsd'] > price_threshold].copy()
        
        print(f"  Full dataset: {len(full_dataset)} molecules")
        print(f"  Active molecules: {len(active_dataset)}")
        print(f"  Low price actives (≤${price_threshold}): {len(low_active_dataset)}")
        print(f"  High price actives (>${price_threshold}): {len(high_active_dataset)}")

        # ==========================================
        # 2. CLUSTER DISTRIBUTIONS & DENSITY METRICS
        # ==========================================
        print("\n[2/7] Computing cluster density metrics...")
        full_dist = compute_cluster_distribution(full_dataset, n_clusters=cluster_count)
        low_dist = compute_cluster_distribution(low_active_dataset, n_clusters=cluster_count)
        high_dist = compute_cluster_distribution(high_active_dataset, n_clusters=cluster_count)
        
        low_density_metrics = compute_cluster_density_metrics(low_dist, full_dist, cluster_count)
        high_density_metrics = compute_cluster_density_metrics(high_dist, full_dist, cluster_count)
        
        print(f"  Low actives - Clusters occupied: {low_density_metrics['n_clusters_occupied']}/{cluster_count}")
        print(f"  Low actives - Normalized entropy: {low_density_metrics['normalized_entropy']:.3f}")
        print(f"  Low actives - Gini Coefficient: {low_density_metrics['gini_coefficient']:.3f}")
        
        print(f"  High actives - Clusters occupied: {high_density_metrics['n_clusters_occupied']}/{cluster_count}")
        print(f"  High actives - Normalized entropy: {high_density_metrics['normalized_entropy']:.3f}")
        print(f"  High actives - Gini Coefficient: {high_density_metrics['gini_coefficient']:.3f}")

        # ==========================================
        # 3. ACTIVE PERCENTAGE PER CLUSTER
        # ==========================================
        print("\n[3/7] Computing active percentages per cluster...")
        low_active_pct = compute_active_percentage_per_cluster(
            full_dataset, low_active_dataset, n_clusters=cluster_count
        )
        high_active_pct = compute_active_percentage_per_cluster(
            full_dataset, high_active_dataset, n_clusters=cluster_count
        )

        # ==========================================
        # 4. TANIMOTO SIMILARITY PER CLUSTER
        # ==========================================
        print("\n[4/7] Computing Tanimoto similarities per cluster...")
        print("  Computing for full dataset...")
        full_tanimoto = compute_tanimoto_per_cluster(full_dataset, n_clusters=cluster_count)
        print("  Computing for low price actives...")
        low_tanimoto = compute_tanimoto_per_cluster(low_active_dataset, n_clusters=cluster_count)
        print("  Computing for high price actives...")
        high_tanimoto = compute_tanimoto_per_cluster(high_active_dataset, n_clusters=cluster_count)

        # ==========================================
        # 5. OVERALL TANIMOTO SIMILARITY (ENTIRE DATASET)
        # ==========================================
        print("\n[5/7] Computing overall Tanimoto similarities...")
        print("  Computing for full dataset (may take a moment)...")
        full_overall_tanimoto = calculate_overall_tanimoto_similarity(
            full_dataset[FINGERPRINT_COLS].values, max_samples=1000, random_state=seed
        )
        print(f"    Mean: {full_overall_tanimoto['mean']:.4f} (from {full_overall_tanimoto['n_samples']} samples, {full_overall_tanimoto['n_pairs']:,} pairs)")
        
        print("  Computing for low price actives...")
        low_overall_tanimoto = calculate_overall_tanimoto_similarity(
            low_active_dataset[FINGERPRINT_COLS].values, max_samples=1000, random_state=seed
        )
        print(f"    Mean: {low_overall_tanimoto['mean']:.4f} (from {low_overall_tanimoto['n_samples']} samples, {low_overall_tanimoto['n_pairs']:,} pairs)")
        
        print("  Computing for high price actives...")
        high_overall_tanimoto = calculate_overall_tanimoto_similarity(
            high_active_dataset[FINGERPRINT_COLS].values, max_samples=1000, random_state=seed
        )
        print(f"    Mean: {high_overall_tanimoto['mean']:.4f} (from {high_overall_tanimoto['n_samples']} samples, {high_overall_tanimoto['n_pairs']:,} pairs)")

        # ==========================================
        # 6. 2D EMBEDDING FOR VISUALIZATION
        # ==========================================
        print(f"\n[6/7] Computing 2D embedding ({embedding_method.upper()})...")
        full_fingerprints = full_dataset[FINGERPRINT_COLS].values
        full_embedding = get_2d_embedding(full_fingerprints, method=embedding_method, random_state=seed)
        
        # Store embedding coordinates in dataset
        full_dataset['embed_x'] = full_embedding[:, 0]
        full_dataset['embed_y'] = full_embedding[:, 1]
        
        # Get embeddings for subsets (using indices from full dataset)
        low_indices = low_active_dataset.index.tolist()
        high_indices = high_active_dataset.index.tolist()
        
        # Map indices to positions in full_dataset
        full_idx_to_pos = {idx: pos for pos, idx in enumerate(full_dataset.index)}
        low_positions = [full_idx_to_pos[idx] for idx in low_indices if idx in full_idx_to_pos]
        high_positions = [full_idx_to_pos[idx] for idx in high_indices if idx in full_idx_to_pos]

        # ==========================================
        # 7. CREATE VISUALIZATIONS
        # ==========================================
        print("\n[7/7] Creating visualizations...")
        
        # Plot 1: Low actives cluster scatter (separate)
        print("  Creating low actives scatter plot...")
        low_embedding = full_embedding[low_positions]
        low_clusters = full_dataset.iloc[low_positions]['Cluster'].values
        plot_cluster_scatter(
            low_embedding, low_clusters,
            f'{AID_no} - Low Price Actives (≤${price_threshold}) by Cluster',
            f'{aid_output}/low_actives_clusters.png'
        )
        
        # Plot 2: High actives cluster scatter (separate)
        print("  Creating high actives scatter plot...")
        high_embedding = full_embedding[high_positions]
        high_clusters = full_dataset.iloc[high_positions]['Cluster'].values
        plot_cluster_scatter(
            high_embedding, high_clusters,
            f'{AID_no} - High Price Actives (>${price_threshold}) by Cluster',
            f'{aid_output}/high_actives_clusters.png'
        )
        
        # Plot 3: Side-by-side comparison
        print("  Creating side-by-side comparison plot...")
        plot_low_high_comparison(
            low_embedding, low_clusters, high_embedding, high_clusters,
            f'{AID_no} - Low vs High Price Actives Comparison',
            f'{aid_output}/low_high_comparison.png'
        )
        
        # Plot 4: Combined plot with both on same axes
        print("  Creating combined actives plot...")
        plot_combined_actives(
            full_embedding, full_dataset, low_positions, high_positions,
            f'{AID_no} - Low and High Price Actives Combined ({embedding_method.upper()} Projection)',
            f'{aid_output}/combined_actives.png'
        )
        
        # Plot 5: Cluster distribution comparison
        print("  Creating cluster distribution plot...")
        plot_cluster_distribution_comparison(
            low_dist, high_dist, full_dist, cluster_count,
            f'{AID_no} - Cluster Distribution Comparison',
            f'{aid_output}/cluster_distribution.png'
        )
        
        # Plot 6: Active percentage heatmap
        print("  Creating active percentage heatmap...")
        plot_active_percentage_heatmap(
            low_active_pct, high_active_pct, cluster_count,
            f'{AID_no} - Active Percentage per Cluster',
            f'{aid_output}/active_percentage_heatmap.png'
        )
        
        # Plot 7: Tanimoto similarity comparison
        print("  Creating Tanimoto similarity plot...")
        plot_tanimoto_comparison(
            full_tanimoto, low_tanimoto, high_tanimoto,
            full_overall_tanimoto, low_overall_tanimoto, high_overall_tanimoto,
            cluster_count,
            f'{AID_no} - Tanimoto Similarity Analysis',
            f'{aid_output}/tanimoto_comparison.png'
        )
        
        # Plot 8: Summary dashboard
        print("  Creating summary dashboard...")
        plot_summary_dashboard(
            low_density_metrics, high_density_metrics,
            full_tanimoto, low_tanimoto, high_tanimoto,
            full_overall_tanimoto, low_overall_tanimoto, high_overall_tanimoto,
            len(low_active_dataset), len(high_active_dataset),
            f'{AID_no} - Analysis Summary Dashboard',
            f'{aid_output}/summary_dashboard.png'
        )
        
        # Create text summary report
        print("  Creating summary report...")
        create_summary_report(
            AID_no, low_density_metrics, high_density_metrics,
            low_active_pct, high_active_pct,
            full_tanimoto, low_tanimoto, high_tanimoto,
            full_overall_tanimoto, low_overall_tanimoto, high_overall_tanimoto,
            len(low_active_dataset), len(high_active_dataset), len(full_dataset),
            f'{aid_output}/summary_report.txt'
        )
        
        # Save metrics to CSV for further analysis
        print("  Saving metrics to CSV...")
        
        # Cluster-level metrics
        cluster_metrics = pd.DataFrame({
            'cluster_id': range(cluster_count),
            'full_count': [full_dist.get(i, 0) for i in range(cluster_count)],
            'low_active_count': [low_dist.get(i, 0) for i in range(cluster_count)],
            'high_active_count': [high_dist.get(i, 0) for i in range(cluster_count)],
            'low_active_pct': [low_active_pct.get(i, 0) for i in range(cluster_count)],
            'high_active_pct': [high_active_pct.get(i, 0) for i in range(cluster_count)],
            'full_tanimoto': [full_tanimoto.get(i, np.nan) for i in range(cluster_count)],
            'low_tanimoto': [low_tanimoto.get(i, np.nan) for i in range(cluster_count)],
            'high_tanimoto': [high_tanimoto.get(i, np.nan) for i in range(cluster_count)]
        })
        cluster_metrics.to_csv(f'{aid_output}/cluster_metrics.csv', index=False)
        
        # Summary metrics
        summary_metrics = pd.DataFrame([{
            'AID': AID_no,
            'n_full': len(full_dataset),
            'n_low_actives': len(low_active_dataset),
            'n_high_actives': len(high_active_dataset),
            'low_clusters_occupied': low_density_metrics['n_clusters_occupied'],
            'high_clusters_occupied': high_density_metrics['n_clusters_occupied'],
            'low_normalized_entropy': low_density_metrics['normalized_entropy'],
            'high_normalized_entropy': high_density_metrics['normalized_entropy'],
            'low_gini': low_density_metrics['gini_coefficient'],
            'high_gini': high_density_metrics['gini_coefficient'],
            'low_kl_divergence': low_density_metrics['kl_divergence_from_full'],
            'high_kl_divergence': high_density_metrics['kl_divergence_from_full'],
            'low_top5_concentration': low_density_metrics['top_5_concentration'],
            'high_top5_concentration': high_density_metrics['top_5_concentration'],
            # Per-cluster Tanimoto (mean of cluster means)
            'low_mean_cluster_tanimoto': np.nanmean(list(low_tanimoto.values())),
            'high_mean_cluster_tanimoto': np.nanmean(list(high_tanimoto.values())),
            'full_mean_cluster_tanimoto': np.nanmean(list(full_tanimoto.values())),
            # Overall Tanimoto (all pairwise comparisons)
            'full_overall_tanimoto_mean': full_overall_tanimoto['mean'],
            'full_overall_tanimoto_std': full_overall_tanimoto['std'],
            'low_overall_tanimoto_mean': low_overall_tanimoto['mean'],
            'low_overall_tanimoto_std': low_overall_tanimoto['std'],
            'high_overall_tanimoto_mean': high_overall_tanimoto['mean'],
            'high_overall_tanimoto_std': high_overall_tanimoto['std'],
        }])
        summary_metrics.to_csv(f'{aid_output}/summary_metrics.csv', index=False)
        
        print(f"\nCompleted analysis for {AID_no}")
        print(f"Output saved to: {aid_output}")
        print('=' * 60 + '\n')