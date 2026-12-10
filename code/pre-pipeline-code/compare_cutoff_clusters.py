'''

The code used to analyze the clustered data results. Can be used to determine any leakage across clusters and various intra/inter cluster metrics. 

USAGE:

    python compare_cutoff_clusters.py --directory DATA-DIRECTORY --output_directory OUTPUT-DIRECTORY
'''

import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import seaborn as sns
from collections import defaultdict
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
    Returns NaN if fewer than 2 molecules.
    """
    if fingerprints.shape[0] < 2:
        return np.nan
    similarities = tanimoto_similarity(fingerprints, fingerprints)
    n = fingerprints.shape[0]
    sim_matrix = similarities.reshape(n, n)
    upper_tri_indices = np.triu_indices(n, k=1)
    pairwise_sims = sim_matrix[upper_tri_indices]
    return np.mean(pairwise_sims)


def compute_cluster_metrics(full_dataset, target_col, cluster_count, seed, price_threshold=500):
    """
    Cluster a dataset and compute per-cluster and aggregate metrics.

    Returns:
    --------
    cluster_df : pd.DataFrame
        Per-cluster metrics (cluster_id, size, n_actives, avg_similarity, etc.)
    summary : dict
        Aggregate metrics across all clusters for this dataset.
    full_dataset : pd.DataFrame
        The dataset with 'Cluster' column added.
    """
    if('Cluster' not in full_dataset.columns):
        kmeans = KMeans(n_clusters=cluster_count, random_state=seed, n_init=10).fit(
            full_dataset[FINGERPRINT_COLS].values
        )
        full_dataset = full_dataset.copy()
        full_dataset['Cluster'] = kmeans.labels_

    active_dataset = full_dataset[full_dataset[target_col] == 1]
    low_active_dataset = active_dataset[active_dataset['priceUsd'] <= price_threshold]
    high_active_dataset = active_dataset[active_dataset['priceUsd'] > price_threshold]

    cluster_records = []
    for cid in range(cluster_count):
        cluster_mask = full_dataset['Cluster'] == cid
        cluster_data = full_dataset[cluster_mask]
        cluster_fps = cluster_data[FINGERPRINT_COLS].values

        cluster_actives = cluster_data[cluster_data[target_col] == 1]
        cluster_low = cluster_actives[cluster_actives['priceUsd'] <= price_threshold] if 'priceUsd' in cluster_actives.columns else pd.DataFrame()
        cluster_high = cluster_actives[cluster_actives['priceUsd'] > price_threshold] if 'priceUsd' in cluster_actives.columns else pd.DataFrame()

        avg_sim = calculate_average_pairwise_similarity(cluster_fps) if len(cluster_fps) >= 2 else np.nan

        # Similarity among actives only within this cluster
        active_fps = cluster_actives[FINGERPRINT_COLS].values if len(cluster_actives) > 0 else np.empty((0, len(FINGERPRINT_COLS)))
        active_sim = calculate_average_pairwise_similarity(active_fps) if len(active_fps) >= 2 else np.nan

        cluster_records.append({
            'cluster_id': cid,
            'size': len(cluster_data),
            'n_actives': len(cluster_actives),
            'n_low_price_actives': len(cluster_low),
            'n_high_price_actives': len(cluster_high),
            'frac_active': len(cluster_actives) / len(cluster_data) if len(cluster_data) > 0 else 0,
            'avg_intra_cluster_similarity': avg_sim,
            'avg_active_similarity': active_sim,
        })

    cluster_df = pd.DataFrame(cluster_records)

    # Aggregate summary metrics
    n_active_clusters = (cluster_df['n_actives'] > 0).sum()
    mean_cluster_sim = cluster_df['avg_intra_cluster_similarity'].mean()
    weighted_cluster_sim = np.average(
        cluster_df['avg_intra_cluster_similarity'].dropna(),
        weights=cluster_df.loc[cluster_df['avg_intra_cluster_similarity'].notna(), 'size']
    ) if cluster_df['avg_intra_cluster_similarity'].notna().any() else np.nan

    mean_active_sim = cluster_df['avg_active_similarity'].dropna().mean()

    # Concentration: max fraction of total actives in a single cluster
    total_actives = cluster_df['n_actives'].sum()
    max_active_concentration = cluster_df['n_actives'].max() / total_actives if total_actives > 0 else 0

    # Gini coefficient of active distribution across clusters
    active_counts = cluster_df['n_actives'].values.astype(float)
    if active_counts.sum() > 0:
        sorted_counts = np.sort(active_counts)
        n = len(sorted_counts)
        index = np.arange(1, n + 1)
        gini = (2 * np.sum(index * sorted_counts) - (n + 1) * np.sum(sorted_counts)) / (n * np.sum(sorted_counts))
    else:
        gini = np.nan

    summary = {
        'total_molecules': len(full_dataset),
        'total_actives': int(total_actives),
        'total_low_price_actives': int(cluster_df['n_low_price_actives'].sum()),
        'total_high_price_actives': int(cluster_df['n_high_price_actives'].sum()),
        'n_clusters': cluster_count,
        'n_active_clusters': int(n_active_clusters),
        'mean_cluster_similarity': mean_cluster_sim,
        'weighted_mean_cluster_similarity': weighted_cluster_sim,
        'mean_active_intra_cluster_similarity': mean_active_sim,
        'max_active_concentration': max_active_concentration,
        'active_gini_coefficient': gini,
        'mean_cluster_size': cluster_df['size'].mean(),
        'std_cluster_size': cluster_df['size'].std(),
    }

    return cluster_df, summary, full_dataset


def discover_structure(top_directory):
    """
    Discover the subdirectory structure under top_directory.
    Expects: top_directory/cutoff_{value}/AID_{number}.csv

    Returns:
    --------
    cutoff_aid_map : dict
        {cutoff_value_str: {aid_name: filepath}}
    all_aids : sorted list of all AID names found
    all_cutoffs : sorted list of all cutoff value strings
    """
    cutoff_aid_map = {}
    all_aids = set()

    for subdir in sorted(os.listdir(top_directory)):
        subdir_path = os.path.join(top_directory, subdir)
        if not os.path.isdir(subdir_path):
            continue
        # Extract cutoff value from directory name (e.g., "cutoff_0.3" -> "0.3")
        cutoff_val = subdir.replace('cutoff_', '') if subdir.startswith('cutoff_') else subdir

        cutoff_aid_map[cutoff_val] = {}
        for f in sorted(os.listdir(subdir_path)):
            if f.endswith('.csv'):
                aid_name = f.replace('.csv', '')
                cutoff_aid_map[cutoff_val][aid_name] = os.path.join(subdir_path, f)
                all_aids.add(aid_name)

    # Sort cutoffs numerically if possible, otherwise alphabetically
    try:
        all_cutoffs = sorted(cutoff_aid_map.keys(), key=float)
    except ValueError:
        all_cutoffs = sorted(cutoff_aid_map.keys())

    all_aids = sorted(all_aids)
    return cutoff_aid_map, all_aids, all_cutoffs


def plot_metric_comparison(comparison_df, metric_col, ylabel, title, output_path, all_cutoffs):
    """
    Bar plot of a single metric across cutoffs for one AID.
    """
    fig, ax = plt.subplots(figsize=(max(6, len(all_cutoffs) * 0.8), 5))
    cutoffs_present = comparison_df['cutoff'].tolist()
    values = comparison_df[metric_col].tolist()

    bars = ax.bar(range(len(cutoffs_present)), values, color=sns.color_palette('viridis', len(cutoffs_present)))
    ax.set_xticks(range(len(cutoffs_present)))
    ax.set_xticklabels(cutoffs_present, rotation=45, ha='right')
    ax.set_xlabel('Cutoff Value')
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, values)):
        if not np.isnan(val):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f'{val:.4f}', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_cluster_similarity_distributions(cluster_dfs_by_cutoff, aid_name, output_path):
    """
    Overlaid histograms / KDE of per-cluster avg similarity across cutoffs.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    for cutoff_val, cdf in cluster_dfs_by_cutoff.items():
        vals = cdf['avg_intra_cluster_similarity'].dropna()
        if len(vals) > 1:
            ax.hist(vals, bins=20, alpha=0.4, label=f'cutoff={cutoff_val}', density=True)
    ax.set_xlabel('Avg Intra-Cluster Tanimoto Similarity')
    ax.set_ylabel('Density')
    ax.set_title(f'{aid_name}: Cluster Similarity Distribution by Cutoff')
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_active_distribution_comparison(cluster_dfs_by_cutoff, aid_name, output_path):
    """
    Box plot comparing the distribution of actives per cluster across cutoffs.
    """
    plot_data = []
    for cutoff_val, cdf in cluster_dfs_by_cutoff.items():
        for _, row in cdf.iterrows():
            plot_data.append({'cutoff': cutoff_val, 'n_actives': row['n_actives']})
    if not plot_data:
        return

    plot_df = pd.DataFrame(plot_data)
    fig, ax = plt.subplots(figsize=(max(6, len(cluster_dfs_by_cutoff) * 0.8), 5))
    sns.boxplot(data=plot_df, x='cutoff', y='n_actives', ax=ax, palette='viridis')
    ax.set_xlabel('Cutoff Value')
    ax.set_ylabel('Actives per Cluster')
    ax.set_title(f'{aid_name}: Active Distribution Across Clusters by Cutoff')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_heatmap_per_aid(cluster_dfs_by_cutoff, aid_name, metric_col, title, output_path):
    """
    Heatmap showing a per-cluster metric across cutoffs for one AID.
    Rows = clusters, Columns = cutoffs.
    Only shows clusters that have data in at least one cutoff.
    """
    # Build a matrix: rows = cluster_id, cols = cutoff
    cutoffs = list(cluster_dfs_by_cutoff.keys())
    max_clusters = max(len(cdf) for cdf in cluster_dfs_by_cutoff.values())

    matrix = np.full((max_clusters, len(cutoffs)), np.nan)
    for j, cutoff_val in enumerate(cutoffs):
        cdf = cluster_dfs_by_cutoff[cutoff_val]
        for i, row in cdf.iterrows():
            cid = int(row['cluster_id'])
            if cid < max_clusters:
                matrix[cid, j] = row[metric_col]

    # Filter to rows with at least one non-NaN
    row_mask = ~np.all(np.isnan(matrix), axis=1)
    if row_mask.sum() == 0:
        return
    filtered_matrix = matrix[row_mask]
    cluster_ids = np.where(row_mask)[0]

    # Limit to reasonable size for visualization
    if filtered_matrix.shape[0] > 50:
        # Show top 50 clusters by mean value
        row_means = np.nanmean(filtered_matrix, axis=1)
        top_idx = np.argsort(row_means)[-50:]
        filtered_matrix = filtered_matrix[top_idx]
        cluster_ids = cluster_ids[top_idx]

    fig, ax = plt.subplots(figsize=(max(6, len(cutoffs) * 1.2), max(6, len(cluster_ids) * 0.25)))
    sns.heatmap(filtered_matrix, xticklabels=cutoffs,
                yticklabels=[f'C{c}' for c in cluster_ids],
                cmap='viridis', ax=ax, annot=filtered_matrix.shape[0] <= 20)
    ax.set_xlabel('Cutoff Value')
    ax.set_ylabel('Cluster ID')
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()



if __name__ == '__main__':

    parser = argparse.ArgumentParser(
        description='Compare cluster-based metrics across cutoff subdirectories for each AID.'
    )
    parser.add_argument('--directory', required=True,
                        help='Top-level directory containing cutoff_* subdirectories')
    parser.add_argument('--output_directory', required=True, dest='output',
                        help='Output directory for results and plots')
    parser.add_argument('--target_col', default='PUBCHEM_ACTIVITY_OUTCOME',
                        help='Column name for activity labels')
    parser.add_argument('--cluster_count', type=int, default=100,
                        help='Number of KMeans clusters')
    parser.add_argument('--random_seed', type=int, default=0, dest='seed',
                        help='Random seed for KMeans')
    parser.add_argument('--price_threshold', type=float, default=500,
                        help='Price threshold for low/high split')
    parser.add_argument('--skip_plots', action='store_true',
                        help='Skip plot generation (only save CSVs)')

    given_args = parser.parse_args()
    top_directory = given_args.directory
    output_dir = given_args.output
    target_col = given_args.target_col
    cluster_count = given_args.cluster_count
    seed = given_args.seed
    price_threshold = given_args.price_threshold
    skip_plots = given_args.skip_plots

    os.makedirs(output_dir, exist_ok=True)

    # Discover directory structure
    cutoff_aid_map, all_aids, all_cutoffs = discover_structure(top_directory)

    print(f'Found {len(all_cutoffs)} cutoff directories: {all_cutoffs}')
    print(f'Found {len(all_aids)} unique AIDs: {all_aids}')
    print()

    # ---- Compute metrics for every (cutoff, AID) pair ----
    # Stores: all_summaries[(cutoff, aid)] = summary dict
    #         all_cluster_dfs[(cutoff, aid)] = cluster_df
    all_summaries = {}
    all_cluster_dfs = {}

    for cutoff_val in all_cutoffs:
        for aid_name in all_aids:
            if aid_name not in cutoff_aid_map.get(cutoff_val, {}):
                print(f'  [SKIP] {aid_name} not found in cutoff_{cutoff_val}')
                continue

            filepath = cutoff_aid_map[cutoff_val][aid_name]
            print(f'Processing cutoff={cutoff_val}, {aid_name} ...')

            full_dataset = pd.read_csv(filepath, header=0)
            cluster_count = len(np.unique(full_dataset['Cluster']))
            cluster_df, summary, _ = compute_cluster_metrics(
                full_dataset, target_col, cluster_count, seed, price_threshold
            )

            all_summaries[(cutoff_val, aid_name)] = summary
            all_cluster_dfs[(cutoff_val, aid_name)] = cluster_df

    # ---- Build comparison DataFrames per AID ----
    for aid_name in all_aids:
        aid_output = os.path.join(output_dir, aid_name)
        os.makedirs(aid_output, exist_ok=True)

        # Collect summaries across cutoffs for this AID
        rows = []
        cluster_dfs_by_cutoff = {}
        for cutoff_val in all_cutoffs:
            key = (cutoff_val, aid_name)
            if key in all_summaries:
                row = {'cutoff': cutoff_val}
                row.update(all_summaries[key])
                rows.append(row)
                cluster_dfs_by_cutoff[cutoff_val] = all_cluster_dfs[key]

        if not rows:
            print(f'  No data for {aid_name}, skipping.')
            continue

        comparison_df = pd.DataFrame(rows)
        comparison_df.to_csv(os.path.join(aid_output, 'summary_comparison.csv'), index=False)
        print(f'\n=== {aid_name} Summary Comparison ===')
        print(comparison_df.to_string(index=False))
        print()

        # Save per-cluster details for each cutoff
        for cutoff_val, cdf in cluster_dfs_by_cutoff.items():
            cdf.to_csv(os.path.join(aid_output, f'cluster_details_cutoff_{cutoff_val}.csv'), index=False)

        if skip_plots:
            continue

        # ---- Plots ----

        # 1. Mean intra-cluster similarity across cutoffs
        plot_metric_comparison(
            comparison_df, 'mean_cluster_similarity',
            'Mean Intra-Cluster Similarity', f'{aid_name}: Mean Cluster Similarity vs Cutoff',
            os.path.join(aid_output, 'mean_cluster_similarity.png'), all_cutoffs
        )

        # 2. Weighted mean cluster similarity
        plot_metric_comparison(
            comparison_df, 'weighted_mean_cluster_similarity',
            'Weighted Mean Cluster Similarity', f'{aid_name}: Weighted Mean Cluster Similarity vs Cutoff',
            os.path.join(aid_output, 'weighted_mean_cluster_similarity.png'), all_cutoffs
        )

        # 3. Mean active intra-cluster similarity
        plot_metric_comparison(
            comparison_df, 'mean_active_intra_cluster_similarity',
            'Mean Active Intra-Cluster Similarity',
            f'{aid_name}: Mean Active Similarity vs Cutoff',
            os.path.join(aid_output, 'mean_active_similarity.png'), all_cutoffs
        )

        # 4. Number of active-containing clusters
        plot_metric_comparison(
            comparison_df, 'n_active_clusters',
            'Num Active Clusters', f'{aid_name}: Active-Containing Clusters vs Cutoff',
            os.path.join(aid_output, 'n_active_clusters.png'), all_cutoffs
        )

        # 5. Active Gini coefficient
        plot_metric_comparison(
            comparison_df, 'active_gini_coefficient',
            'Gini Coefficient', f'{aid_name}: Active Distribution Gini vs Cutoff',
            os.path.join(aid_output, 'active_gini.png'), all_cutoffs
        )

        # 6. Cluster similarity distributions (overlaid)
        plot_cluster_similarity_distributions(
            cluster_dfs_by_cutoff, aid_name,
            os.path.join(aid_output, 'cluster_similarity_distributions.png')
        )

        # 7. Active distribution box plots
        plot_active_distribution_comparison(
            cluster_dfs_by_cutoff, aid_name,
            os.path.join(aid_output, 'active_distribution_boxplot.png')
        )

        # 8. Heatmap of per-cluster similarity across cutoffs
        plot_heatmap_per_aid(
            cluster_dfs_by_cutoff, aid_name, 'avg_intra_cluster_similarity',
            f'{aid_name}: Per-Cluster Similarity Across Cutoffs',
            os.path.join(aid_output, 'cluster_similarity_heatmap.png')
        )

        # 9. Heatmap of actives per cluster across cutoffs
        plot_heatmap_per_aid(
            cluster_dfs_by_cutoff, aid_name, 'n_actives',
            f'{aid_name}: Actives Per Cluster Across Cutoffs',
            os.path.join(aid_output, 'cluster_actives_heatmap.png')
        )

    # ---- Global cross-AID comparison ----
    global_output = os.path.join(output_dir, '_global_comparison')
    os.makedirs(global_output, exist_ok=True)

    # Build a master DataFrame with all (cutoff, AID) summaries
    master_rows = []
    for (cutoff_val, aid_name), summary in all_summaries.items():
        row = {'cutoff': cutoff_val, 'AID': aid_name}
        row.update(summary)
        master_rows.append(row)

    if master_rows:
        master_df = pd.DataFrame(master_rows)
        master_df.to_csv(os.path.join(global_output, 'all_summaries.csv'), index=False)

        if not skip_plots and len(all_aids) > 1:
            # Cross-AID comparison: mean cluster similarity per cutoff, grouped by AID
            for metric, ylabel, fname in [
                ('mean_cluster_similarity', 'Mean Cluster Similarity', 'global_mean_cluster_sim.png'),
                ('weighted_mean_cluster_similarity', 'Weighted Mean Cluster Sim', 'global_weighted_cluster_sim.png'),
                ('mean_active_intra_cluster_similarity', 'Mean Active Cluster Sim', 'global_active_sim.png'),
                ('n_active_clusters', 'Num Active Clusters', 'global_n_active_clusters.png'),
                ('active_gini_coefficient', 'Gini Coefficient', 'global_gini.png'),
            ]:
                fig, ax = plt.subplots(figsize=(max(8, len(all_cutoffs) * 1.5), 6))
                pivot = master_df.pivot(index='AID', columns='cutoff', values=metric)
                # Reorder columns to match cutoff order
                pivot = pivot[[c for c in all_cutoffs if c in pivot.columns]]
                pivot.plot(kind='bar', ax=ax, colormap='viridis')
                ax.set_ylabel(ylabel)
                ax.set_title(f'Cross-AID: {ylabel} by Cutoff')
                ax.legend(title='Cutoff', bbox_to_anchor=(1.05, 1), loc='upper left')
                plt.tight_layout()
                plt.savefig(os.path.join(global_output, fname), dpi=150, bbox_inches='tight')
                plt.close()

    print('\n=== Done ===')
    print(f'Results saved to: {output_dir}')
