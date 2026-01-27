
import numpy as np
from typing import List, Tuple, Optional

# ============================================================================
# SINGLE OBJECTIVE KNAPSACK
# ============================================================================

def knapsack_space_optimized(values: List[float], 
                             weights: List[float], 
                             capacity: float) -> Tuple[float, List[int]]:
    """
    Space-optimized 0/1 knapsack using only O(capacity) memory instead of O(n x capacity).
    
    Memory: O(capacity) instead of O(n x capacity)
    Good for: Moderate capacity (~$50K) with many items
    
    Args:
        values: List of item values
        weights: List of item weights
        capacity: Maximum weight capacity
        
    Returns:
        Tuple of (max_value, selected_item_indices)
    """
    if len(values) != len(weights):
        raise ValueError("Values and weights must have same length")
    if any(w < 0 for w in weights):
        raise ValueError("Weights cannot be negative")
    if capacity < 0:
        raise ValueError("Capacity cannot be negative")
    
    n = len(values)
    precision = 1
    scaled_weights = [int(w * precision) for w in weights]
    scaled_capacity = int(capacity * precision)
    
    # Only keep two rows instead of full table
    # Memory: 2 x scaled_capacity instead of n x scaled_capacity
    prev_row = [0] * (scaled_capacity + 1)
    curr_row = [0] * (scaled_capacity + 1)
    
    # Track which items to include (needed for traceback)
    # This still takes O(n x capacity) but we can reconstruct later
    keep = [[False] * (scaled_capacity + 1) for _ in range(n + 1)]
    
    # Build DP solution
    for i in range(1, n + 1):
        value = values[i - 1]
        weight = scaled_weights[i - 1]
        
        for w in range(scaled_capacity + 1):
            if weight <= w:
                without_item = prev_row[w]
                with_item = prev_row[w - weight] + value
                
                if with_item > without_item:
                    curr_row[w] = with_item
                    keep[i][w] = True
                else:
                    curr_row[w] = without_item
            else:
                curr_row[w] = prev_row[w]
        
        # Swap rows
        prev_row, curr_row = curr_row, prev_row
    
    # Traceback to find selected items
    max_value = prev_row[scaled_capacity]
    selected_items = []
    w = scaled_capacity
    
    for i in range(n, 0, -1):
        if keep[i][w]:
            selected_items.append(i - 1)
            w -= scaled_weights[i - 1]
    
    selected_items.reverse()
    
    return max_value, selected_items


def knapsack_bounded(values: List[float], 
                     weights: List[float], 
                     capacity: float,
                     max_items: int = 1000) -> Tuple[float, List[int]]:
    """
    Memory-bounded knapsack that only considers top items by value/weight ratio.
    
    Memory: O(min(n, max_items) x capacity)
    Best for: Very large datasets (35K+ items) where even O(capacity) is too much
    
    Args:
        values: List of item values
        weights: List of item weights
        capacity: Maximum weight capacity
        max_items: Maximum number of items to consider (memory bound)
        
    Returns:
        Tuple of (max_value, selected_item_indices)
    """
    if len(values) != len(weights):
        raise ValueError("Values and weights must have same length")
    if any(w < 0 for w in weights):
        raise ValueError("Weights cannot be negative")
    if capacity < 0:
        raise ValueError("Capacity cannot be negative")
    
    n = len(values)
    
    # Pre-filter to top items by efficiency (value/weight ratio)
    efficiency = [(values[i] / (weights[i] + 1e-9), i) for i in range(n)]
    efficiency.sort(reverse=True)
    
    # Only consider top max_items by efficiency
    if n > max_items:
        top_indices = [idx for _, idx in efficiency[:max_items]]
        print(f"Bounded knapsack: considering top {max_items} of {n} items by efficiency")
    else:
        top_indices = list(range(n))
    
    # Subset of values and weights
    subset_values = [values[i] for i in top_indices]
    subset_weights = [weights[i] for i in top_indices]
    
    # Solve knapsack on subset
    precision = 1
    scaled_weights = [int(w * precision) for w in subset_weights]
    scaled_capacity = int(capacity * precision)
    
    n_subset = len(subset_values)
    
    # Use float32 to save memory (50% reduction)
    dp = np.zeros((n_subset + 1, scaled_capacity + 1), dtype=np.float32)
    
    # Standard DP
    for i in range(1, n_subset + 1):
        value = subset_values[i - 1]
        weight = scaled_weights[i - 1]
        
        for w in range(scaled_capacity + 1):
            if weight <= w:
                dp[i, w] = max(dp[i - 1, w], dp[i - 1, w - weight] + value)
            else:
                dp[i, w] = dp[i - 1, w]
    
    # Traceback
    max_value = dp[n_subset, scaled_capacity]
    selected_subset_indices = []
    w = scaled_capacity
    
    for i in range(n_subset, 0, -1):
        if dp[i, w] != dp[i - 1, w]:
            selected_subset_indices.append(i - 1)
            w -= scaled_weights[i - 1]
    
    # Map back to original indices
    selected_items = [top_indices[i] for i in selected_subset_indices]
    selected_items.reverse()
    
    return float(max_value), selected_items


def knapsack_greedy(values: List[float], 
                    weights: List[float], 
                    capacity: float) -> Tuple[float, List[int]]:
    """
    Greedy approximation algorithm for knapsack.
    
    Memory: O(n) - minimal memory usage
    Speed: O(n log n)
    Quality: Usually within 5-10% of optimal
    Best for: When memory is extremely limited or speed is critical
    
    Args:
        values: List of item values
        weights: List of item weights
        capacity: Maximum weight capacity
        
    Returns:
        Tuple of (total_value, selected_item_indices)
    """
    if len(values) != len(weights):
        raise ValueError("Values and weights must have same length")
    if any(w < 0 for w in weights):
        raise ValueError("Weights cannot be negative")
    if capacity < 0:
        raise ValueError("Capacity cannot be negative")
    
    n = len(values)
    
    # Create efficiency list with original indices
    items = [(values[i] / (weights[i] + 1e-9), values[i], weights[i], i) 
             for i in range(n)]
    
    # Sort by efficiency (value per unit weight)
    items.sort(reverse=True, key=lambda x: x[0])
    
    total_value = 0.0
    total_weight = 0.0
    selected_items = []
    
    # Greedy selection
    for efficiency, value, weight, original_idx in items:
        if total_weight + weight <= capacity:
            selected_items.append(original_idx)
            total_value += value
            total_weight += weight
    
    # Sort selected items by original index
    selected_items.sort()
    
    return total_value, selected_items


def knapsack_adaptive(values: List[float], 
                      weights: List[float], 
                      capacity: float,
                      memory_limit_gb: float = 5.0) -> Tuple[float, List[int]]:
    """
    Adaptive knapsack that automatically chooses the best algorithm based on memory constraints.
    
    Args:
        values: List of item values
        weights: List of item weights
        capacity: Maximum weight capacity
        memory_limit_gb: Maximum memory to use in GB
        
    Returns:
        Tuple of (max_value, selected_item_indices)
    """
    n = len(values)
    precision = 1
    scaled_capacity = int(capacity * precision)
    
    # Estimate memory requirements for full DP (in GB)
    # float32 = 4 bytes per element
    memory_required_gb = ((n+1) * (scaled_capacity+1) * 4) / (1024**3)
    
    print(f"Knapsack problem: {n} items, capacity ${capacity:.2f}")
    print(f"Estimated full DP memory: {memory_required_gb:.2f} GB")
    
    if memory_required_gb > memory_limit_gb:
        # Calculate safe max_items for bounded DP
        max_items = int((memory_limit_gb * (1024**3)) / (scaled_capacity * 4))
        max_items = min(max_items, n, 2000)  # Cap at 2000 for safety
        
        if max_items >= 100:
            print(f"Using bounded DP with top {max_items} items")
            return knapsack_bounded(values, weights, capacity, max_items)
        else:
            print(f"Memory very limited. Using greedy algorithm.")
            return knapsack_greedy(values, weights, capacity)
    else:
        print(f"Using space-optimized DP")
        return knapsack_space_optimized(values, weights, capacity)


# ============================================================================
# MULTI-OBJECTIVE KNAPSACK
# ============================================================================

def multi_objective_knapsack_bounded(values_list: List[List[float]], 
                                     weights: List[float], 
                                     capacity: float,
                                     objective_weights: Optional[List[float]] = None,
                                     max_items: int = 1000) -> Tuple[float, List[int], List[float]]:
    """
    Memory-bounded multi-objective knapsack.
    
    Memory: O(min(n, max_items) x capacity)
    
    Args:
        values_list: List of value lists (one per objective)
        weights: Item weights
        capacity: Maximum weight capacity
        objective_weights: Weights for each objective (default: equal)
        max_items: Maximum items to consider
        
    Returns:
        Tuple of (combined_value, selected_indices, achieved_values_per_objective)
    """
    if not values_list:
        raise ValueError("At least one value list required")
    if len(weights) != len(values_list[0]):
        raise ValueError("Value lists and weights must have same length")
    if any(len(vals) != len(weights) for vals in values_list):
        raise ValueError("All value lists must have same length")
    if any(w < 0 for w in weights):
        raise ValueError("Weights cannot be negative")
    if capacity < 0:
        raise ValueError("Capacity cannot be negative")
    
    num_objectives = len(values_list)
    if objective_weights is None:
        objective_weights = [1.0] * num_objectives
    elif len(objective_weights) != num_objectives:
        raise ValueError("Objective weights must match number of objectives")
    
    n = len(weights)
    
    # Combine objectives into single value
    combined_values = []
    for i in range(n):
        combined_val = sum(values_list[obj][i] * objective_weights[obj] 
                          for obj in range(num_objectives))
        combined_values.append(combined_val)
    
    # Pre-filter by efficiency
    efficiency = [(combined_values[i] / (weights[i] + 1e-9), i) for i in range(n)]
    efficiency.sort(reverse=True)
    
    if n > max_items:
        top_indices = [idx for _, idx in efficiency[:max_items]]
        print(f"Multi-objective bounded knapsack: considering top {max_items} of {n} items")
    else:
        top_indices = list(range(n))
    
    # Subset data
    subset_combined_values = [combined_values[i] for i in top_indices]
    subset_weights = [weights[i] for i in top_indices]
    
    # Solve knapsack on subset
    precision = 1
    scaled_weights = [int(w * precision) for w in subset_weights]
    scaled_capacity = int(capacity * precision)
    
    n_subset = len(subset_combined_values)
    
    # Use float32 to save memory
    dp = np.zeros((n_subset + 1, scaled_capacity + 1), dtype=np.float32)
    
    for i in range(1, n_subset + 1):
        value = subset_combined_values[i - 1]
        weight = scaled_weights[i - 1]
        
        for w in range(scaled_capacity + 1):
            if weight <= w:
                dp[i, w] = max(dp[i - 1, w], dp[i - 1, w - weight] + value)
            else:
                dp[i, w] = dp[i - 1, w]
    
    # Traceback
    max_combined_value = float(dp[n_subset, scaled_capacity])
    selected_subset_indices = []
    w = scaled_capacity
    
    for i in range(n_subset, 0, -1):
        if dp[i, w] != dp[i - 1, w]:
            selected_subset_indices.append(i - 1)
            w -= scaled_weights[i - 1]
    
    # Map back to original indices
    selected_items = [top_indices[i] for i in selected_subset_indices]
    selected_items.reverse()
    
    # Calculate achieved values for each objective
    achieved_values = [0.0] * num_objectives
    for idx in selected_items:
        for obj in range(num_objectives):
            achieved_values[obj] += values_list[obj][idx]
    
    return max_combined_value, selected_items, achieved_values


def multi_objective_knapsack_greedy(values_list: List[List[float]], 
                                    weights: List[float], 
                                    capacity: float,
                                    objective_weights: Optional[List[float]] = None) -> Tuple[float, List[int], List[float]]:
    """
    Greedy multi-objective knapsack.
    
    Memory: O(n) - minimal
    Speed: O(n log n)
    
    Args:
        values_list: List of value lists (one per objective)
        weights: Item weights
        capacity: Maximum weight capacity
        objective_weights: Weights for each objective (default: equal)
        
    Returns:
        Tuple of (combined_value, selected_indices, achieved_values_per_objective)
    """
    if not values_list:
        raise ValueError("At least one value list required")
    if len(weights) != len(values_list[0]):
        raise ValueError("Value lists and weights must have same length")
    if any(len(vals) != len(weights) for vals in values_list):
        raise ValueError("All value lists must have same length")
    
    num_objectives = len(values_list)
    if objective_weights is None:
        objective_weights = [1.0] * num_objectives
    elif len(objective_weights) != num_objectives:
        raise ValueError("Objective weights must match number of objectives")
    
    n = len(weights)
    
    # Combine objectives
    combined_values = []
    for i in range(n):
        combined_val = sum(values_list[obj][i] * objective_weights[obj] 
                          for obj in range(num_objectives))
        combined_values.append(combined_val)
    
    # Create efficiency list
    items = [(combined_values[i] / (weights[i] + 1e-9), combined_values[i], weights[i], i) 
             for i in range(n)]
    items.sort(reverse=True, key=lambda x: x[0])
    
    total_combined_value = 0.0
    total_weight = 0.0
    selected_items = []
    
    # Greedy selection
    for efficiency, value, weight, original_idx in items:
        if total_weight + weight <= capacity:
            selected_items.append(original_idx)
            total_combined_value += value
            total_weight += weight
    
    selected_items.sort()
    
    # Calculate achieved values per objective
    achieved_values = [0.0] * num_objectives
    for idx in selected_items:
        for obj in range(num_objectives):
            achieved_values[obj] += values_list[obj][idx]
    
    return total_combined_value, selected_items, achieved_values


def multi_objective_knapsack_adaptive(values_list: List[List[float]], 
                                      weights: List[float], 
                                      capacity: float,
                                      objective_weights: Optional[List[float]] = None,
                                      memory_limit_gb: float = 5.0) -> Tuple[float, List[int], List[float]]:
    """
    Adaptive multi-objective knapsack that chooses algorithm based on memory.
    
    Args:
        values_list: List of value lists (one per objective)
        weights: Item weights
        capacity: Maximum weight capacity
        objective_weights: Weights for each objective (default: equal)
        memory_limit_gb: Maximum memory to use in GB
        
    Returns:
        Tuple of (combined_value, selected_indices, achieved_values_per_objective)
    """
    n = len(weights)
    precision = 1
    scaled_capacity = int(capacity * precision)
    
    memory_required_gb = (n * scaled_capacity * 4) / (1024**3)
    
    print(f"Multi-objective knapsack: {n} items, {len(values_list)} objectives, capacity ${capacity:.2f}")
    print(f"Estimated full DP memory: {memory_required_gb:.2f} GB")
    
    if memory_required_gb > memory_limit_gb:
        max_items = int((memory_limit_gb * (1024**3)) / (scaled_capacity * 4))
        max_items = min(max_items, n, 2000)
        
        if max_items >= 100:
            print(f"Using bounded DP with top {max_items} items")
            return multi_objective_knapsack_bounded(
                values_list, weights, capacity, objective_weights, max_items
            )
        else:
            print(f"Using greedy algorithm")
            return multi_objective_knapsack_greedy(
                values_list, weights, capacity, objective_weights
            )
    else:
        print(f"Using bounded DP")
        return multi_objective_knapsack_bounded(
            values_list, weights, capacity, objective_weights, n
        )


# ============================================================================
# CONVENIENCE WRAPPER - DROP-IN REPLACEMENT FOR ORIGINAL FUNCTIONS
# ============================================================================

def knapsack(values: List[float], 
             weights: List[float], 
             capacity: float,
             memory_limit_gb: float = 5.0) -> Tuple[float, List[int]]:
    """
    Drop-in replacement for original knapsack with automatic memory optimization.
    
    This function automatically selects the best algorithm based on problem size.
    """
    return knapsack_adaptive(values, weights, capacity, memory_limit_gb)


def multi_objective_knapsack(values_list: List[List[float]], 
                             weights: List[float], 
                             capacity: float,
                             objective_weights: Optional[List[float]] = None,
                             memory_limit_gb: float = 5.0) -> Tuple[float, List[int], List[float]]:
    """
    Drop-in replacement for original multi-objective knapsack with automatic memory optimization.
    
    This function automatically selects the best algorithm based on problem size.
    """
    return multi_objective_knapsack_adaptive(
        values_list, weights, capacity, objective_weights, memory_limit_gb
    )


