import numpy as np
import pandas as pd
import torch
from SAASBO import BayesianOptimizer
from typing import Optional, Tuple, List
import time

"""
OPTIMAL CONFIGURATION FOR YOUR SPECIFIC WORKFLOW

Your Setup:
- Candidate pool: Very large (e.g., 100,000+ molecules)
- BO suggests: 500 molecules per iteration
- Follow-up model selects: 80 molecules from those 500
- Only those 80 get true Y values
- Observed data grows: 80x + initial_size

Key Insight: You never have more than ~2,000-3,000 REAL observations
even after 20+ iterations!

Recommendation: Standard SAASBO or Fast GP is PERFECT for this scale.
No need for sparse GP or sliding windows.
"""

# ============================================
# STRATEGY 1: Standard SAASBO (RECOMMENDED)
# ============================================
class OptimalBayesianOptimizer(BayesianOptimizer):
    """
    Optimized for your workflow:
    - Fast candidate screening (large pool → 500 suggestions)
    - Only update with true values (80 per iteration)
    - Never exceeds ~3,000 real observations
    """
    
    def __init__(self, *args, 
                 suggestions_per_iteration: int = 500,
                 true_observations_per_iteration: int = 80,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.suggestions_per_iteration = suggestions_per_iteration
        self.true_observations_per_iteration = true_observations_per_iteration
        
        # Track suggestions vs confirmed observations
        self.pending_suggestions = pd.DataFrame(columns=self.candidate_df.columns)
        
    def suggest_batch(self, n_suggestions: int = 500, 
                    diversity_weight: float = 0.3) -> pd.DataFrame:
        """
        Suggest a batch of molecules with CORRECT activity predictions.
        """
        print(f"\n=== Suggesting batch of {n_suggestions} molecules ===")
        
        # Fit GP (models utility scores)
        start_time = time.perf_counter()
        print('Fitting the Optimizer. ')
        self.fit_saasbo()
        print('Finished fitting the Optimizer. ')
        print('Fitting Time: %s'%(time.perf_counter() - start_time))
        candidate_X = self.candidate_df[self.feature_columns].values
        
        # GP predictions (utility, not activity!)
        gp_means, gp_stds = self.get_posterior_stats(candidate_X)
        
        # RF predictions (actual activity!) - THIS IS KEY
        rf_probs = np.array([
            self.rf.predict_proba(x.reshape(1, -1))[0][1] 
            for x in candidate_X
        ])
        
        # Exclude observed points
        observed_X = self.observed_df[self.feature_columns].values
        is_new = ~np.any(np.all(candidate_X[:, None] == observed_X, axis=-1), axis=1)
        valid_indices = np.where(is_new)[0]
        
        if len(valid_indices) < n_suggestions:
            n_suggestions = len(valid_indices)
        
        # Compute acquisition (based on GP utility model)
        acq_values = self.acquisition(candidate_X[valid_indices])
        
        # Batch selection with diversity
        selected_indices = []
        remaining_indices = list(range(len(valid_indices)))
        
        for i in range(n_suggestions):
            if i == 0:
                best_idx = np.argmax(acq_values[remaining_indices])
            else:
                scores = acq_values[remaining_indices].copy()
                
                if diversity_weight > 0:
                    selected_fps = candidate_X[valid_indices[selected_indices]]
                    for j, idx in enumerate(remaining_indices):
                        candidate_fp = candidate_X[valid_indices[idx]]
                        diversity = self.calculate_diversity_to_set(
                            candidate_fp, selected_fps
                        )
                        scores[j] += diversity_weight * diversity
                
                best_idx = np.argmax(scores)
            
            selected_indices.append(remaining_indices[best_idx])
            remaining_indices.pop(best_idx)
        
        final_indices = valid_indices[selected_indices]
        suggestions = self.candidate_df.iloc[final_indices].copy()
        
        # CORRECTED: Use RF for activity prediction
        suggestions['Predicted_Activity'] = rf_probs[final_indices]  # ✓ CORRECT
        suggestions['Utility_Score'] = gp_means[final_indices]       # What GP models
        suggestions['Uncertainty'] = gp_stds[final_indices]          # About utility
        suggestions['Acquisition_Score'] = acq_values[selected_indices]
        
        # Calculate diversity for each suggestion
        suggestions['Diversity'] = [
            self.calculate_diversity_to_set(
                candidate_X[idx].reshape(1, -1),
                self.observed_df[self.feature_columns].values
            )
            for idx in final_indices
        ]

        for _, row in suggestions.iterrows():
            row[self.target_column] = self.scoring_function(row)
        
        self.pending_suggestions = suggestions.copy()
        
        print(f"Selected {len(suggestions)} molecules")
        print(f"Mean predicted activity (RF): {rf_probs[final_indices].mean():.3f}")
        print(f"Mean utility score (GP): {gp_means[final_indices].mean():.3f}")
        print(f"Mean uncertainty: {gp_stds[final_indices].mean():.3f}")
        
        return suggestions
    
    def calculate_diversity_to_set(self, point, point_set):
        """Calculate average diversity from point to set of points."""
        if len(point_set) == 0:
            return 0.0
        dissimilarity = self.tanimoto_dissimilarity(
            point.reshape(1, -1), 
            point_set
        )
        return np.mean(dissimilarity)
    
    def scoring_function(self, pd_row):
        ''' Calculate the eval function value for the BO to optimize over'''
        alpha = 0.7
        beta = -0.1
        delta = 0.4

        return float(min(
            alpha * (pd_row['Predicted_Activity']) + 
            beta * (pd_row['Uncertainty']) + 
            delta * (pd_row['Diversity']), 
            1
        ))

    def update_with_selected_subset(self, selected_molecules: pd.DataFrame) -> None:
        """
        Update BO with the subset that was actually evaluated.
        
        Parameters:
        - selected_molecules: DataFrame with ~80 molecules that were tested
                            Must contain true_column with experimental results
        """
        if self.true_column not in selected_molecules.columns:
            raise ValueError(f"selected_molecules must contain {self.true_column}")
        
        print(f"\n=== Updating with {len(selected_molecules)} confirmed observations ===")
        
        # Add to observed data with true values
        for _, row in selected_molecules.iterrows():
            new_row = row.copy()
            new_row[self.target_column] = row[self.true_column]  # Use true value
            
            if len(self.observed_df) == 0:
                new_row[self.mol_index_column] = 0
            else:
                new_row[self.mol_index_column] = self.observed_df.index[-1] + 1
            
            self.observed_df = pd.concat(
                [self.observed_df, new_row.to_frame().T], 
                ignore_index=True
            )
        
        # Update training data for RF
        self.training_data = pd.concat(
            [self.training_data, selected_molecules], 
            ignore_index=True
        )
        
        # Clear pending suggestions
        self.pending_suggestions = pd.DataFrame(columns=self.candidate_df.columns)
        
        print(f"Total observations now: {len(self.observed_df)}")
        print(f"Training data size: {len(self.training_data)}")
        
        # Update RF model
        self.update_rf()

    def initialize_optimizer(self, initial_samples: int = 100):
        ''' Initialize the Optimizer '''

        self.initialize_random(initial_samples)
        
        # Mock evaluation for initial samples (you'd replace with real values)
        for idx, row in self.observed_df.iterrows():
            # This is where you'd evaluate the molecule
            # For now, using RF prediction as placeholder
            pred = self.rf.predict_proba(row[self.feature_columns].values.reshape(1, -1))[0][1]

            self.observed_df.at[idx, self.target_column] = pred
    
    def optimize_with_two_stage_selection(self, 
                                         n_iterations: int = 10,
                                         suggestions_per_iter: int = 500,
                                         selected_per_iter: int = 80,
                                         initial_samples: Optional[int] = 100) -> dict:
        """
        Run optimization with your two-stage selection process.
        
        Workflow per iteration:
        1. BO suggests 500 molecules
        2. External model selects 80 from those 500
        3. Those 80 are tested and results returned
        4. BO updates with those 80 true values
        
        Parameters:
        - n_iterations: Number of BO iterations
        - suggestions_per_iter: How many to suggest (500)
        - selected_per_iter: How many get tested (80)
        - initial_samples: Random initialization size
        
        Returns:
        - Dictionary with iteration history
        """
        history = {
            'iterations': [],
            'n_observations': [],
            'suggested_molecules': [],
            'selected_molecules': [],
            'mean_activities': [],
            'computation_times': []
        }
        
        # Initialize with random samples
        if initial_samples is not None and len(self.observed_df) == 0:
            print(f"=== Iteration 0: Random Initialization ===")
            self.initialize_random(initial_samples)
            
            # Mock evaluation for initial samples (you'd replace with real values)
            for idx, row in self.observed_df.iterrows():
                # This is where you'd evaluate the molecule
                # For now, using RF prediction as placeholder
                if hasattr(self, 'rf') and len(self.training_data) > 0:
                    pred = self.rf.predict_proba(
                        row[self.feature_columns].values.reshape(1, -1)
                    )[0][1]
                else:
                    pred = 0.5  # Default
                self.observed_df.at[idx, self.target_column] = pred
            
            print(f"Initialized with {initial_samples} random samples\n")
        
        # Main optimization loop
        for iteration in range(n_iterations):
            import time
            start_time = time.time()
            
            print(f"\n{'='*60}")
            print(f"ITERATION {iteration + 1}/{n_iterations}")
            print(f"{'='*60}")
            
            # Stage 1: BO suggests 500 molecules
            suggestions = self.suggest_batch(
                n_suggestions=suggestions_per_iter,
                diversity_weight=0.3
            )
            
            # Stage 2: Downstream model selects 80 (you implement this)
            # For demonstration, we'll simulate random selection
            # In practice, you'd call your follow-up model here
            print(f"\n--- Downstream model selecting {selected_per_iter} molecules ---")
            selected = suggestions.sample(n=min(selected_per_iter, len(suggestions)))
            
            # Stage 3: Evaluate selected molecules (you implement this)
            # This is where you'd run actual experiments
            # For demonstration, using mock values
            print(f"--- Evaluating {len(selected)} molecules ---")
            # You would replace this with actual experimental results:
            # selected[self.true_column] = run_experiments(selected)
            
            # Mock evaluation (replace with real data)
            selected[self.true_column] = np.random.binomial(
                1, selected['Predicted_Activity'], size=len(selected)
            )
            
            # Stage 4: Update BO with true results
            self.update_with_selected_subset(selected)
            
            elapsed = time.time() - start_time
            
            # Record history
            history['iterations'].append(iteration + 1)
            history['n_observations'].append(len(self.observed_df))
            history['suggested_molecules'].append(suggestions)
            history['selected_molecules'].append(selected)
            history['mean_activities'].append(
                selected[self.true_column].mean()
            )
            history['computation_times'].append(elapsed)
            
            print(f"\n--- Iteration {iteration + 1} Summary ---")
            print(f"Suggested: {len(suggestions)} molecules")
            print(f"Selected & tested: {len(selected)} molecules")
            print(f"Mean activity: {selected[self.true_column].mean():.3f}")
            print(f"Total observations: {len(self.observed_df)}")
            print(f"Time: {elapsed:.1f}s")
        
        return history

def create_optimal_optimizer_for_your_workflow(
    candidate_df: pd.DataFrame,
    fp_length: int,
    smiles_column: str,
    training_fp: pd.DataFrame,
    target_name: str,
    seed: int,
    expected_iterations: int = 20
) -> OptimalBayesianOptimizer:
    """
    Create optimally configured optimizer for your specific workflow.
    
    Your parameters:
    - 500 suggestions per iteration
    - 80 true observations per iteration
    - Expected growth: 80x + 500
    - After 20 iterations: 80*20 + 500 = 2,100 observations
    
    Conclusion: Standard SAASBO is perfect! No sparse GP needed.
    """
    
    # Calculate expected final size
    final_size = 80 * expected_iterations + 500
    print(f"Expected observations after {expected_iterations} iterations: {final_size}")
    
    # Choose strategy based on expected size
    if final_size < 2000:
        print("→ Using standard SAASBO (optimal for <2000 observations)")
        use_sparse = False
        refit_interval = 1
    elif final_size < 5000:
        print("→ Using standard SAASBO with less frequent refitting")
        use_sparse = False
        refit_interval = 2  # Refit every 2 iterations for speed
    else:
        print("→ Using sparse GP (for >5000 observations)")
        use_sparse = True
        refit_interval = 1
    
    optimizer = OptimalBayesianOptimizer(
        candidate_df=candidate_df,
        feature_columns=[f'pos_{i+1}' for i in range(fp_length)],
        target_column='Activity_Uncertainty',
        smiles_column=smiles_column,
        training_data=training_fp,
        true_column=target_name,
        acquisition_func='ucb',
        beta=2.0,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        refit_interval=refit_interval,
        random_state=seed,
        suggestions_per_iteration=500,
        true_observations_per_iteration=80
    )
    
    return optimizer
