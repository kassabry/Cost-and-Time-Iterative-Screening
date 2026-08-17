"""
Pareto Frontier Campaign Simulation
====================================
Simulates multi-round active learning campaigns over a molecular pool with
binary activity labels and per-molecule costs. Sweeps a tradeoff parameter λ
to map out the Pareto front of (total_cost, total_actives_found).

Usage:
    python pareto_campaign_sim.py                  # run with synthetic data
    python pareto_campaign_sim.py --pool pool.csv  # run with real data

Pool CSV expected columns:
    smiles (optional), cost, activity  (activity ∈ {0, 1})
    + any feature columns you want the surrogate to use

Author: scaffold for integration into your pipeline
"""

import argparse
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Protocol

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import os
import random

warnings.filterwarnings("ignore", category=UserWarning)

# ============================================================================
# Configuration
# ============================================================================

@dataclass
class CampaignConfig:
    """All knobs for a campaign simulation."""
    batch_size: int = 80            # molecules selected per round
    n_rounds: int = 10              # number of selection rounds
    n_initial: int = 40             # size of initial random training set
    n_lambdas: int = 21             # number of λ values to sweep [0, 1]
    n_seeds: int = 5                # replicates per λ
    surrogate_type: str = "rf"      # 'rf' or 'plugin' (bring your own)
    pool_size: int = 5000           # for synthetic data generation
    n_features: int = 50            # for synthetic data generation
    active_rate: float = 0.10       # fraction of pool that is active
    cost_distribution: str = "lognormal"  # 'uniform', 'lognormal', 'clustered'
    chebyshev: bool = False         # use Chebyshev scalarization
    diversity_weight: float = 0.0   # 0 = off, >0 = penalize intra-batch similarity
    random_state: int = 42


# ============================================================================
# Synthetic Data Generation
# ============================================================================

def generate_synthetic_pool(cfg: CampaignConfig, seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic molecular pool with features, binary activity,
    and per-molecule costs. Costs are correlated with activity to make
    the tradeoff non-trivial (active-rich regions are more expensive).
    """
    rng = np.random.default_rng(seed)

    n = cfg.pool_size
    d = cfg.n_features

    # Features: two clusters, one enriched in actives
    cluster = rng.choice([0, 1], size=n, p=[0.6, 0.4])
    X = rng.standard_normal((n, d)).astype(np.float32)
    X[cluster == 1] += 0.5  # shift cluster 1

    # Activity: higher probability in cluster 1
    p_active = np.where(cluster == 0, cfg.active_rate * 0.3, cfg.active_rate * 2.5)
    p_active = np.clip(p_active, 0, 1)
    activity = rng.binomial(1, p_active).astype(np.int8)

    # Costs: correlated with cluster (active-rich cluster is pricier)
    if cfg.cost_distribution == "lognormal":
        base_cost = rng.lognormal(mean=1.0, sigma=0.5, size=n)
        base_cost[cluster == 1] *= 1.8  # active-rich cluster costs more
    elif cfg.cost_distribution == "uniform":
        base_cost = rng.uniform(1, 10, size=n)
    elif cfg.cost_distribution == "clustered":
        base_cost = np.where(cluster == 0, rng.uniform(1, 3, n), rng.uniform(5, 15, n))
    else:
        raise ValueError(f"Unknown cost distribution: {cfg.cost_distribution}")

    cost = np.round(base_cost, 2)

    feature_cols = [f"f{i}" for i in range(d)]
    df = pd.DataFrame(X, columns=feature_cols)
    df["activity"] = activity
    df["cost"] = cost
    df["cluster"] = cluster  # ground truth, not used by surrogate

    print(f"Pool: {n} molecules, {activity.sum()} actives ({activity.mean():.1%}), "
          f"mean cost={cost.mean():.2f}, median cost={np.median(cost):.2f}")
    return df


# ============================================================================
# Surrogate Model Interface
# ============================================================================

class SurrogateModel(Protocol):
    def fit(self, X: np.ndarray, y: np.ndarray) -> None: ...
    def predict_proba(self, X: np.ndarray) -> np.ndarray: ...


class RFSurrogate:
    """Random Forest surrogate for binary activity prediction."""

    def __init__(self, random_state: int = 42):
        self.model_params = {
            'n_estimators' : 4000,
            'max_depth': 50,
            'min_samples_split': 2,
            'min_samples_leaf': 3,
            'max_features': 'sqrt',
            'class_weight': 'balanced',
            'criterion' : 'log_loss',
            'n_jobs': -1,
        }
        self.model = RandomForestClassifier(**self.model_params)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(X, y)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return P(active) for each molecule."""
        proba = self.model.predict_proba(X)
        # Handle edge case where only one class is in training set
        if proba.shape[1] == 1:
            if self.model.classes_[0] == 1:
                return proba[:, 0]
            else:
                return np.zeros(len(X))
        return proba[:, 1]


# ============================================================================
# Acquisition Functions
# ============================================================================

def score_candidates(
    pred_activity: np.ndarray,
    costs: np.ndarray,
    lam: float,
    chebyshev: bool = False,
) -> np.ndarray:
    """
    Score candidates using λ-weighted tradeoff between predicted activity
    and normalized cost.

    Linear scalarization:
        score = λ * pred_activity - (1 - λ) * norm_cost

    Chebyshev scalarization:
        score = -max(λ * (1 - pred_activity), (1 - λ) * norm_cost)
        (negative because we want to maximize score)
    """
    # Normalize cost to [0, 1]
    c_min, c_max = costs.min(), costs.max()
    if c_max > c_min:
        norm_cost = (costs - c_min) / (c_max - c_min)
    else:
        norm_cost = np.zeros_like(costs)

    if chebyshev:
        # Chebyshev: minimize the max weighted deviation from utopia (1, 0)
        dev_activity = lam * (1.0 - pred_activity)
        dev_cost = (1.0 - lam) * norm_cost
        score = -np.maximum(dev_activity, dev_cost)
    else:
        # Linear scalarization
        score = lam * pred_activity - (1.0 - lam) * norm_cost

    return score


def select_batch_greedy(
    scores: np.ndarray,
    features: Optional[np.ndarray],
    batch_size: int,
    diversity_weight: float = 0.0,
) -> np.ndarray:
    """
    Greedy batch selection. If diversity_weight > 0, apply a DPP-like
    penalization: after selecting each molecule, down-weight candidates
    that are similar (cosine similarity) to the selected set.
    """
    if diversity_weight <= 0 or features is None:
        # Pure top-k
        return np.argsort(scores)[-batch_size:][::-1]

    # Diversity-aware greedy
    selected = []
    adjusted_scores = scores.copy()

    # Precompute norms for cosine similarity
    if(diversity_weight != 0):
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        normed = features / norms

    for _ in range(batch_size):
        idx = np.argmax(adjusted_scores)
        selected.append(idx)
        adjusted_scores[idx] = -np.inf
        
        if(diversity_weight != 0):
            # Penalize similar candidates
            sim = normed @ normed[idx]
            adjusted_scores -= diversity_weight * np.abs(sim)

    return np.array(selected)


# ============================================================================
# Campaign Simulator
# ============================================================================

@dataclass
class CampaignResult:
    """Outcome of a single campaign run."""
    lam: float
    seed: int
    total_cost: float
    total_actives: int
    total_selected: int
    round_costs: list = field(default_factory=list)
    round_actives: list = field(default_factory=list)
    round_cumulative_cost: list = field(default_factory=list)
    round_cumulative_actives: list = field(default_factory=list)


def run_single_campaign(
    pool: pd.DataFrame,
    feature_cols: list[str],
    cfg: CampaignConfig,
    lam: float,
    seed: int,
    training_pool : pd.DataFrame, 
    activity_col : str = 'PUBCHEM_ACTIVITY_OUTCOME',
    cost_col : str = 'priceUsd',
) -> CampaignResult:
    """
    Run one full campaign: K rounds of (predict → select batch → observe).
    """
    FINGERPRINT_COLS = [f'pos_{i}' for i in range(1, 1025)]
    rng = np.random.default_rng(seed)
    n = len(pool)

    X_all = pool[feature_cols]
    y_all = pool[activity_col].values
    costs_all = pool[cost_col].values

    # Track which molecules are available vs. already selected
    available = np.ones(n, dtype=bool)

    # Random initial training set
    if(len(training_pool) == 0):
        init_indices = rng.choice(n, size=cfg.n_initial, replace=False)
        train_indices = list(init_indices)
        available[init_indices] = False
    else:
        train_indices = []

    # Initialize surrogate
    surrogate = RFSurrogate(random_state=seed)

    result = CampaignResult(lam=lam, seed=seed, total_cost=0.0, total_actives=0, total_selected=0)

    for round_idx in range(cfg.n_rounds):
        # print(f'Running round: {round_idx}')
        # Train surrogate on current labeled set
        if(len(training_pool) == 0):
            X_train = X_all.loc[train_indices][FINGERPRINT_COLS].values
            y_train = y_all[train_indices]
            surrogate.fit(X_train, y_train)
        else:
            X_train = training_pool[FINGERPRINT_COLS].values
            y_train = training_pool[activity_col].values
            surrogate.fit(X_train, y_train)
        

        # Score available candidates
        avail_idx = np.where(available)[0]
        if len(avail_idx) == 0:
            break

        actual_batch = min(cfg.batch_size, len(avail_idx))
        pred_activity = surrogate.predict_proba(X_all.loc[avail_idx][FINGERPRINT_COLS].values)

        scores = score_candidates(
            pred_activity, costs_all[avail_idx], lam, chebyshev=cfg.chebyshev
        )

        # Select batch
        local_selected = select_batch_greedy(
            scores,
            X_all.loc[avail_idx].values if cfg.diversity_weight > 0 else None,
            actual_batch,
            cfg.diversity_weight,
        )
        global_selected = avail_idx[local_selected]

        # Observe outcomes
        round_actives = int(y_all[global_selected].sum())
        round_cost = float(costs_all[global_selected].sum())

        # Update state
        available[global_selected] = False
        train_indices.extend(global_selected.tolist())

        result.total_actives += round_actives
        result.total_cost += round_cost
        result.total_selected += actual_batch
        result.round_actives.append(round_actives)
        result.round_costs.append(round_cost)
        result.round_cumulative_actives.append(result.total_actives)
        result.round_cumulative_cost.append(result.total_cost)

    return result


def run_sweep(
    pool: pd.DataFrame,
    feature_cols: list[str],
    cfg: CampaignConfig,
    training_pool : pd.DataFrame,
) -> list[CampaignResult]:
    """Sweep λ values and seeds, returning all campaign results."""
    lambdas = np.linspace(0, 1, cfg.n_lambdas)
    results = []

    total_runs = cfg.n_lambdas * cfg.n_seeds
    print(f"\nRunning {total_runs} campaigns ({cfg.n_lambdas} λ × {cfg.n_seeds} seeds, "
          f"{cfg.n_rounds} rounds × {cfg.batch_size} batch)...")
    
    seeds = [random.randint(0, 10000) for i in range(cfg.n_seeds)]

    for i, lam in enumerate(lambdas):
        for seed in seeds:
            print(f'Lambda Count / Seed: {i} / {seed}')
            #seed = cfg.random_state + s * 1000 + i
            res = run_single_campaign(pool, feature_cols, cfg, lam, seed, training_pool=training_pool)

            results.append(res)

        # Progress
        mean_actives = np.mean([r.total_actives for r in results if r.lam == lam])
        mean_cost = np.mean([r.total_cost for r in results if r.lam == lam])
        print(f"  λ={lam:.2f}: avg actives={mean_actives:.1f}, avg cost={mean_cost:.1f}")

    return results


# ============================================================================
# Oracle Baselines
# ============================================================================

def oracle_knapsack_frontier(
    activities: np.ndarray,
    costs: np.ndarray,
    n_points: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the oracle Pareto front by solving a greedy knapsack at
    different budget levels. This is the theoretical ceiling.

    Uses the efficiency heuristic (activity/cost ratio) which is optimal
    for the fractional relaxation and near-optimal in practice.
    """
    active_mask = activities == 1
    active_costs = costs[active_mask]
    inactive_costs = costs[~active_mask]

    # Sort actives by cost (cheapest first = greedy optimal for 0-1 activity)
    order = np.argsort(active_costs)
    sorted_costs = active_costs[order]
    cumulative_cost = np.cumsum(sorted_costs)
    cumulative_actives = np.arange(1, len(sorted_costs) + 1)

    # Sample budget levels spanning the range
    if len(cumulative_cost) == 0:
        return np.array([0.0]), np.array([0])

    max_budget = cumulative_cost[-1]
    budgets = np.linspace(0, max_budget, n_points)

    oracle_costs = []
    oracle_actives = []
    for budget in budgets:
        n_affordable = np.searchsorted(cumulative_cost, budget, side="right")
        if n_affordable > 0:
            oracle_costs.append(cumulative_cost[n_affordable - 1])
            oracle_actives.append(n_affordable)
        else:
            oracle_costs.append(0.0)
            oracle_actives.append(0)

    return np.array(oracle_costs), np.array(oracle_actives)


def random_baseline(
    pool: pd.DataFrame,
    cfg: CampaignConfig,
    n_seeds: int = 20,
    activity_col : str = 'PUBCHEM_ACTIVITY_OUTCOME',
    cost_col : str = 'priceUsd',
) -> list[CampaignResult]:
    """Random selection baseline (λ is irrelevant)."""
    results = []
    for s in range(n_seeds):
        rng = np.random.default_rng(cfg.random_state + s * 7777)
        n = len(pool)
        order = rng.permutation(n)

        total_to_select = cfg.n_rounds * cfg.batch_size
        selected = order[:min(total_to_select, n)]

        total_actives = int(pool[activity_col].values[selected].sum())
        total_cost = float(pool[cost_col].values[selected].sum())

        results.append(CampaignResult(
            lam=-1, seed=s, total_cost=total_cost,
            total_actives=total_actives, total_selected=len(selected),
        ))
    return results


# ============================================================================
# Pareto Front Extraction
# ============================================================================

def extract_pareto_front(
    costs: np.ndarray,
    actives: np.ndarray,
) -> np.ndarray:
    """
    Extract Pareto-optimal points (minimize cost, maximize actives).
    Returns boolean mask of Pareto-optimal points.
    """
    n = len(costs)
    pareto_mask = np.zeros(n, dtype=bool)

    # Sort by cost ascending
    order = np.argsort(costs)

    max_actives = -1
    for i in order:
        if actives[i] > max_actives:
            max_actives = actives[i]
            pareto_mask[i] = True

    return pareto_mask


def aggregate_and_extract(
    results: list[CampaignResult],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Aggregate results by λ (mean over seeds), then extract Pareto front.
    Returns: (all_costs, all_actives, pareto_costs, pareto_actives)
    """
    df = pd.DataFrame([
        {"lam": r.lam, "cost": r.total_cost, "actives": r.total_actives}
        for r in results
    ])

    # Mean over seeds for each λ
    agg = df.groupby("lam").agg(
        mean_cost=("cost", "mean"),
        mean_actives=("actives", "mean"),
        std_cost=("cost", "std"),
        std_actives=("actives", "std"),
    ).reset_index()

    costs = agg["mean_cost"].values
    actives = agg["mean_actives"].values

    pareto_mask = extract_pareto_front(costs, actives)

    # Sort Pareto front by cost for clean plotting
    p_costs = costs[pareto_mask]
    p_actives = actives[pareto_mask]
    sort_order = np.argsort(p_costs)

    return costs, actives, p_costs[sort_order], p_actives[sort_order]


# ============================================================================
# Visualization
# ============================================================================

def plot_pareto_frontier(
    results: list[CampaignResult],
    pool: pd.DataFrame,
    cfg: CampaignConfig,
    activity_col: str = 'PUBCHEM_ACTIVITY_OUTCOME',
    cost_col : str = 'priceUsd',
    save_path: str = "pareto_frontier.png",
):
    """Full visualization: individual runs, mean Pareto front, oracle, random."""

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # --- Panel 1: All runs + Pareto front ---
    ax = axes[0]
    all_costs, all_actives, p_costs, p_actives = aggregate_and_extract(results)

    # Individual seed results
    for r in results:
        ax.scatter(r.total_cost, r.total_actives, c="steelblue", alpha=0.15, s=15, zorder=2)

    # Mean per λ
    ax.scatter(all_costs, all_actives, c="steelblue", s=40, edgecolors="navy",
               linewidths=0.5, zorder=3, label="Mean per λ")

    # Pareto front
    ax.plot(p_costs, p_actives, "r-o", linewidth=2, markersize=6, zorder=4, label="Pareto front")

    # Oracle
    oracle_costs, oracle_actives = oracle_knapsack_frontier(
        pool[activity_col].values, pool[cost_col].values
    )
    ax.plot(oracle_costs, oracle_actives, "g--", linewidth=2, alpha=0.7, label="Oracle (knapsack)")

    # Random baseline
    rand_results = random_baseline(pool, cfg)
    rand_costs = [r.total_cost for r in rand_results]
    rand_actives = [r.total_actives for r in rand_results]
    ax.scatter(rand_costs, rand_actives, c="gray", marker="x", s=40, alpha=0.5, label="Random")

    ax.set_xlabel("Total Cost", fontsize=12)
    ax.set_ylabel("Total Actives Found", fontsize=12)
    ax.set_title("Pareto Frontier: Cost vs. Actives", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, alpha=0.3)

    # --- Panel 2: Cumulative actives over rounds (selected λ values) ---
    ax = axes[1]
    df_results = pd.DataFrame([
        {"lam": r.lam, "seed": r.seed, "round": i,
         "cum_actives": ca, "cum_cost": cc}
        for r in results
        for i, (ca, cc) in enumerate(zip(r.round_cumulative_actives, r.round_cumulative_cost))
    ])

    lambdas_to_show = [0.0, 0.25, 0.5, 0.75, 1.0]
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(lambdas_to_show)))

    for lam_val, color in zip(lambdas_to_show, colors):
        # Find closest λ
        closest_lam = min(np.linspace(0, 1, cfg.n_lambdas), key=lambda x: abs(x - lam_val))
        subset = df_results[np.isclose(df_results["lam"], closest_lam)]
        if subset.empty:
            continue

        mean_by_round = subset.groupby("round")["cum_actives"].agg(["mean", "std"]).reset_index()
        rounds = mean_by_round["round"].values
        mean_vals = mean_by_round["mean"].values
        std_vals = mean_by_round["std"].fillna(0).values

        ax.plot(rounds + 1, mean_vals, color=color, linewidth=2, label=f"λ={closest_lam:.2f}")
        ax.fill_between(rounds + 1, mean_vals - std_vals, mean_vals + std_vals,
                         color=color, alpha=0.15)

    ax.set_xlabel("Round", fontsize=12)
    ax.set_ylabel("Cumulative Actives Found", fontsize=12)
    ax.set_title("Active Discovery Curves", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # --- Panel 3: Cost efficiency over rounds ---
    ax = axes[2]
    for lam_val, color in zip(lambdas_to_show, colors):
        closest_lam = min(np.linspace(0, 1, cfg.n_lambdas), key=lambda x: abs(x - lam_val))
        subset = df_results[np.isclose(df_results["lam"], closest_lam)]
        if subset.empty:
            continue

        # Efficiency = cumulative actives / cumulative cost
        subset = subset.copy()
        subset["efficiency"] = subset["cum_actives"] / subset["cum_cost"].replace(0, np.nan)
        mean_eff = subset.groupby("round")["efficiency"].mean().reset_index()

        ax.plot(mean_eff["round"] + 1, mean_eff["efficiency"], color=color,
                linewidth=2, label=f"λ={closest_lam:.2f}")

    ax.set_xlabel("Round", fontsize=12)
    ax.set_ylabel("Actives / Cost (Efficiency)", fontsize=12)
    ax.set_title("Cost Efficiency Over Rounds", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nPlot saved to {save_path}")


def plot_lambda_sensitivity(
    results: list[CampaignResult],
    save_path: str = "lambda_sensitivity.png",
):
    """Show how total actives and cost vary as a function of λ."""

    df = pd.DataFrame([
        {"lam": r.lam, "cost": r.total_cost, "actives": r.total_actives}
        for r in results
    ])
    agg = df.groupby("lam").agg(
        mean_cost=("cost", "mean"), std_cost=("cost", "std"),
        mean_actives=("actives", "mean"), std_actives=("actives", "std"),
    ).reset_index()

    fig, ax1 = plt.subplots(figsize=(10, 5))

    color1 = "tab:red"
    ax1.set_xlabel("λ (0=minimize cost, 1=maximize actives)", fontsize=12)
    ax1.set_ylabel("Total Actives Found", color=color1, fontsize=12)
    ax1.errorbar(agg["lam"], agg["mean_actives"], yerr=agg["std_actives"],
                 color=color1, linewidth=2, capsize=3, label="Actives")
    ax1.tick_params(axis="y", labelcolor=color1)

    ax2 = ax1.twinx()
    color2 = "tab:blue"
    ax2.set_ylabel("Total Cost", color=color2, fontsize=12)
    ax2.errorbar(agg["lam"], agg["mean_cost"], yerr=agg["std_cost"],
                 color=color2, linewidth=2, capsize=3, linestyle="--", label="Cost")
    ax2.tick_params(axis="y", labelcolor=color2)

    fig.suptitle("λ Sensitivity Analysis", fontsize=14, fontweight="bold")
    fig.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"λ sensitivity plot saved to {save_path}")


def print_summary_table(results: list[CampaignResult], cfg: CampaignConfig):
    """Print a summary table of Pareto-optimal strategies."""
    all_costs, all_actives, p_costs, p_actives = aggregate_and_extract(results)

    df = pd.DataFrame([
        {"lam": r.lam, "cost": r.total_cost, "actives": r.total_actives}
        for r in results
    ])
    agg = df.groupby("lam").agg(
        mean_cost=("cost", "mean"),
        mean_actives=("actives", "mean"),
    ).reset_index()

    pareto_mask = extract_pareto_front(agg["mean_cost"].values, agg["mean_actives"].values)
    pareto_df = agg[pareto_mask].sort_values("mean_cost")

    max_possible = cfg.n_rounds * cfg.batch_size
    print("\n" + "=" * 65)
    print("PARETO-OPTIMAL STRATEGIES")
    print("=" * 65)
    print(f"{'λ':>6} {'Actives':>10} {'Cost':>10} {'Efficiency':>12} {'Hit Rate':>10}")
    print("-" * 65)
    for _, row in pareto_df.iterrows():
        eff = row["mean_actives"] / row["mean_cost"] if row["mean_cost"] > 0 else float("inf")
        hit_rate = row["mean_actives"] / max_possible
        print(f"{row['lam']:>6.2f} {row['mean_actives']:>10.1f} {row['mean_cost']:>10.1f} "
              f"{eff:>12.4f} {hit_rate:>9.1%}")
    print("=" * 65)


# ============================================================================
# Main
# ============================================================================

# python run_pareto.py --directory ../data/main_data/non_fda/ --training_directory ../data/main_data/fda/ --output_directory ../pareto_analysis/

def run_directory():

    parser = argparse.ArgumentParser(description="Pareto Frontier Campaign Simulation")
    parser.add_argument('--directory', type=str)
    parser.add_argument('--training_directory', type=str)
    parser.add_argument('--output_directory', type=str, default='.')

    parser.add_argument("--batch-size", type=int, default=80)
    parser.add_argument("--n-rounds", type=int, default=10)
    parser.add_argument("--n-lambdas", type=int, default=21)
    parser.add_argument("--n-seeds", type=int, default=10)
    parser.add_argument("--pool-size", type=int, default=5000)
    parser.add_argument("--chebyshev", action="store_true")
    parser.add_argument("--diversity", type=float, default=0.0)

    parser.add_argument('--smiles_col', type=str, default='PUBCHEM_EXT_DATASOURCE_SMILES')
    parser.add_argument('--activity_col', type=str, default='PUBCHEM_ACTIVITY_OUTCOME')
    parser.add_argument('--cost_col', type=str, default='priceUsd')
    args = parser.parse_args()

    cfg = CampaignConfig(
        batch_size=args.batch_size,
        n_rounds=args.n_rounds,
        n_lambdas=args.n_lambdas,
        n_seeds=args.n_seeds,
        pool_size=args.pool_size,
        chebyshev=args.chebyshev,
        diversity_weight=args.diversity,
    )

    for file in os.listdir(args.directory):
        
        full_path = f'{args.directory}/{file}'
        training_path = f'{args.training_directory}/FDA_{file}'
        aid_no = file.split('.')[0]


        print('='*100)
        print(aid_no)
        print('='*100)

        pool = pd.read_csv(full_path)
        feature_cols = [c for c in pool.columns if c not in (args.activity_col, args.cost_col, args.smiles_col, "Cluster")]
        training_pool = pd.read_csv(training_path)

        results = run_sweep(pool, feature_cols, cfg, training_pool=training_pool)

        # Output
        out = Path(f'{args.output_directory}/{aid_no}/')
        os.makedirs(out, exist_ok=True)

        print_summary_table(results, cfg)
        plot_pareto_frontier(results, pool, cfg, save_path=str(out / "pareto_frontier.png"))
        plot_lambda_sensitivity(results, save_path=str(out / "lambda_sensitivity.png"))

        # Save raw results
        raw_df = pd.DataFrame([
            {"lambda": r.lam, "seed": r.seed, "total_cost": r.total_cost,
            "total_actives": r.total_actives, "total_selected": r.total_selected}
            for r in results
        ])
        raw_df.to_csv(str(out / "campaign_results.csv"), index=False)
        print(f"Raw results saved to {out / 'campaign_results.csv'}")


# python run_pareto.py --pool ../data/main_data/non_fda/AID_881.csv --training_pool ../data/main_data/fda/FDA_AID_881.csv --output-dir ../pareto_testing/

def main():
    parser = argparse.ArgumentParser(description="Pareto Frontier Campaign Simulation")
    parser.add_argument("--pool", type=str, default=None, help="Path to pool CSV")
    parser.add_argument('--training_pool', type=str, default=None)

    parser.add_argument("--batch-size", type=int, default=80)
    parser.add_argument("--n-rounds", type=int, default=10)
    parser.add_argument("--n-lambdas", type=int, default=21)
    parser.add_argument("--n-seeds", type=int, default=10)
    parser.add_argument("--pool-size", type=int, default=5000)
    parser.add_argument("--chebyshev", action="store_true")
    parser.add_argument("--diversity", type=float, default=0.0)
    parser.add_argument("--output-dir", type=str, default=".")

    parser.add_argument('--smiles_col', type=str, default='PUBCHEM_EXT_DATASOURCE_SMILES')
    parser.add_argument('--activity_col', type=str, default='PUBCHEM_ACTIVITY_OUTCOME')
    parser.add_argument('--cost_col', type=str, default='priceUsd')
    args = parser.parse_args()

    cfg = CampaignConfig(
        batch_size=args.batch_size,
        n_rounds=args.n_rounds,
        n_lambdas=args.n_lambdas,
        n_seeds=args.n_seeds,
        pool_size=args.pool_size,
        chebyshev=args.chebyshev,
        diversity_weight=args.diversity,
    )

    # Load or generate pool
    if args.pool:
        print(f"Loading pool from {args.pool}")
        pool = pd.read_csv(args.pool)
        # assert "activity" in pool.columns, "Pool must have 'activity' column"
        # assert "cost" in pool.columns, "Pool must have 'cost' column"
        feature_cols = [c for c in pool.columns if c not in (args.activity_col, args.cost_col, args.smiles_col, "Cluster")]
    else:
        print("Generating synthetic pool...")
        pool = generate_synthetic_pool(cfg)
        feature_cols = [c for c in pool.columns if c.startswith("f")]

    if(args.training_pool):
        print(f"Loading training data from {args.training_pool}")
        training_pool = pd.read_csv(args.training_pool)
    else:
        training_pool = pd.DataFrame()
    
    results = run_sweep(pool, feature_cols, cfg, training_pool=training_pool)

    # Output
    out = Path(args.output_dir)
    os.makedirs(out, exist_ok=True)

    print_summary_table(results, cfg)
    plot_pareto_frontier(results, pool, cfg, save_path=str(out / "pareto_frontier.png"))
    plot_lambda_sensitivity(results, save_path=str(out / "lambda_sensitivity.png"))

    # Save raw results
    raw_df = pd.DataFrame([
        {"lambda": r.lam, "seed": r.seed, "total_cost": r.total_cost,
         "total_actives": r.total_actives, "total_selected": r.total_selected}
        for r in results
    ])
    raw_df.to_csv(str(out / "campaign_results.csv"), index=False)
    print(f"Raw results saved to {out / 'campaign_results.csv'}")


if __name__ == "__main__":

    #main()

    run_directory()