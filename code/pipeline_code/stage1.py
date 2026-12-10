"""
Stage 1 - Bayesian Optimization

This module handles the first stage of each iteration:
- Running Bayesian optimization to suggest candidate molecules
- Managing random baseline sampling
- Saving iteration results to checkpoints

Stage 1 outputs are saved to checkpoint directory for:
1. API querying (to get prices)
2. Stage 2 filtering
"""

import os
import time
import csv
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

# Local imports
from BatchedBO import BatchedBayesianOptimizer
from pipeline_utils import get_samples, initialize_water_mol, get_train_target, get_iteration_cost
from config import PipelineConfig
from chemprop_wrapper import ChempropObject


class Stage1Runner:
    """
    Handles Stage 1: Bayesian Optimization for candidate selection.
    
    This class:
    1. Loads state from checkpoint directory
    2. Runs BO to suggest candidates
    3. Samples random baseline set
    4. Saves results for Stage 2
    """
    
    def __init__(self, checkpoint_dir: str):
        """
        Initialize Stage 1 runner.
        
        Args:
            checkpoint_dir: Path to checkpoint directory with initialization files
        """
        self.checkpoint_dir = checkpoint_dir
        
        # Load configuration
        self.config = PipelineConfig.load(os.path.join(checkpoint_dir, 'config.json'))
        
        # State variables
        self.optimizer = None
        self.chemprop_model = None
        self.random_rf = None
        self.candidate_df = None
        self.random_selection_df = None
        self.training_fp = None
        self.train_x = None
        self.train_y = None
        self.current_iteration = 0
        self.total_cost = 0
        
        # Results
        self.iteration_results = None
        self.sampled_random_set = None
        self.water_mol = None
        
        # Accumulated results
        self.all_results = pd.DataFrame()
        self.all_sampled_random = pd.DataFrame()
        self.total_uncertainties = []
        self.total_iterations = []
        
        # Timing
        self.timers = {}
        
    def load_checkpoint(self):
        """Load all necessary data from checkpoint directory."""
        print('Loading checkpoint data...')
        
        # Load config
        self.config = PipelineConfig.load(os.path.join(self.checkpoint_dir, 'config.json'))
        
        # Load candidate dataset
        self.candidate_df = pd.read_csv(os.path.join(self.checkpoint_dir, 'new_fingerprints.csv'))
        
        # Load random selection set
        self.random_selection_df = pd.read_csv(os.path.join(self.checkpoint_dir, 'all_random_selection.csv'))
        
        # Load training data
        self.training_fp = pd.read_csv(os.path.join(self.checkpoint_dir, 'training_data.csv'))
        self.train_x = pd.read_csv(os.path.join(self.checkpoint_dir, 'train_x.csv'))
        self.train_y = pd.read_csv(os.path.join(self.checkpoint_dir, 'train_y.csv'))['train_y'].values
        
        # Load optimizer
        self.optimizer = BatchedBayesianOptimizer.load_model(
            os.path.join(self.checkpoint_dir, 'optimizer.joblib')
        )
        
        # Load iteration state
        iteration_state = pd.read_csv(os.path.join(self.checkpoint_dir, 'iteration_state.csv'))
        self.current_iteration = iteration_state['current_iteration'].values[0]
        
        # Load total cost
        cost_df = pd.read_csv(os.path.join(self.checkpoint_dir, 'total_cost.csv'))
        self.total_cost = cost_df['cost'].values[0]
        
        # Load accumulated results if they exist and have data
        # These may be empty on first iteration after initialization
        results_path = os.path.join(self.checkpoint_dir, 'all_results.csv')
        self.all_results = self._safe_load_csv(results_path)
            
        random_path = os.path.join(self.checkpoint_dir, 'all_sampled_random.csv')
        self.all_sampled_random = self._safe_load_csv(random_path)
        
        # Load uncertainties if they exist
        uncertainties_path = os.path.join(self.checkpoint_dir, 'total_uncertainties.csv')
        unc_df = self._safe_load_csv(uncertainties_path)
        if len(unc_df) > 0 and 'Uncertainties' in unc_df.columns:
            self.total_uncertainties = unc_df['Uncertainties'].tolist()
            self.total_iterations = unc_df['Iteration'].tolist()
        
        # Initialize random RF
        if(self.config.activity_predictor == 'forest'):
            self._initialize_random_rf()
        elif(self.config.activity_predictor == 'chemprop'):
            self._initialize_chemprop()
        
        print(f'Loaded checkpoint. Current iteration: {self.current_iteration}, Total cost: {self.total_cost}')
    
    def _safe_load_csv(self, path: str) -> pd.DataFrame:
        """Safely load a CSV file, returning empty DataFrame if any issues."""
        if not os.path.exists(path):
            return pd.DataFrame()
        
        try:
            # Check file size first
            if os.path.getsize(path) == 0:
                return pd.DataFrame()
            
            df = pd.read_csv(path)
            return df if len(df) > 0 else pd.DataFrame()
        except Exception as e:
            # Catch any exception during file reading
            print(f'Warning: Could not load {path}: {e}')
            return pd.DataFrame()
    
    def _reload_iteration_state(self):
        """Reload iteration state, cost, and models from checkpoint files."""
        # Reload iteration state (Stage 2 may have updated it)
        iteration_state = pd.read_csv(os.path.join(self.checkpoint_dir, 'iteration_state.csv'))
        self.current_iteration = iteration_state['current_iteration'].values[0]
        
        # Reload total cost
        cost_df = pd.read_csv(os.path.join(self.checkpoint_dir, 'total_cost.csv'))
        self.total_cost = cost_df['cost'].values[0]
        
        # Reload accumulated results
        results_path = os.path.join(self.checkpoint_dir, 'all_results.csv')
        self.all_results = self._safe_load_csv(results_path)
        
        random_path = os.path.join(self.checkpoint_dir, 'all_sampled_random.csv')
        self.all_sampled_random = self._safe_load_csv(random_path)
        
        # Reload uncertainties
        uncertainties_path = os.path.join(self.checkpoint_dir, 'total_uncertainties.csv')
        unc_df = self._safe_load_csv(uncertainties_path)
        if len(unc_df) > 0 and 'Uncertainties' in unc_df.columns:
            self.total_uncertainties = unc_df['Uncertainties'].tolist()
            self.total_iterations = unc_df['Iteration'].tolist()
        
        # Reload optimizer (Stage 2 may have updated it with new observations)
        self.optimizer = BatchedBayesianOptimizer.load_model(
            os.path.join(self.checkpoint_dir, 'optimizer.joblib')
        )
        
        # Reload training data (Stage 2 may have added selected molecules)
        self.training_fp = pd.read_csv(os.path.join(self.checkpoint_dir, 'training_data.csv'))
        self.train_x = pd.read_csv(os.path.join(self.checkpoint_dir, 'train_x.csv'))
        self.train_y = pd.read_csv(os.path.join(self.checkpoint_dir, 'train_y.csv'))['train_y'].values
        
        # Reload random selection set (may have been depleted in previous iterations)
        self.random_selection_df = pd.read_csv(os.path.join(self.checkpoint_dir, 'all_random_selection.csv'))
        
        # Retrain random RF with updated training data
        if(self.config.activity_predictor == 'forest'):
            self.random_rf.fit(self.train_x.values, self.train_y)
        elif(self.config.activity_predictor == 'chemprop'):
            self.chemprop_model.train_model(self.training_fp)
        
    def _initialize_random_rf(self):
        """Initialize and train random forest for random baseline."""
        # self.random_rf = RandomForestClassifier(
        #     n_estimators=8000,
        #     max_features='log2',
        #     min_samples_leaf=1,
        #     class_weight='balanced',
        #     n_jobs=-1
        # )
        self.rf_params = {
            'n_estimators' : 4000,
            'max_depth': 50,
            'min_samples_split': 2,
            'min_samples_leaf': 3,
            'max_features': 'sqrt',
            'class_weight': 'balanced',
            'criterion' : 'log_loss',
            'n_jobs': -1,
        }
        self.random_rf = RandomForestClassifier(**self.rf_params)
        self.random_rf.fit(self.train_x.values, self.train_y)

    def _initialize_chemprop(self):
        ''' Initialize the Chemprop model'''
        self.chemprop_model = ChempropObject(smiles_column=self.config.smiles_column,
                                             target_column=self.config.target_column,
                                             random_seed=self.config.seed)
        
        self.chemprop_model.train_model(dataset=self.training_fp)

    def can_continue(self) -> bool:
        """Check if another iteration can be run within budget."""
        return (self.total_cost + self.config.minimum_cost) < self.config.budget
    
    def check_budget_for_iteration(self) -> bool:
        """Check if we can afford another iteration with fixed costs."""
        projected_cost = self.total_cost + self.config.fixed_cost
        return projected_cost < self.config.budget
    
    def run_iteration(self) -> dict:
        """
        Run one iteration of Stage 1.
        
        Returns:
            dict: Results including bo_results, random_results, and metadata
        """
        # Reload iteration state from checkpoint (in case Stage 2 updated it)
        self._reload_iteration_state()
        
        print(f'\n{"="*50}')
        print(f'Stage 1 - Iteration {self.current_iteration}')
        print(f'{"="*50}')
        
        iteration_start = time.time()
        
        # Check budget
        if not self.check_budget_for_iteration():
            print('Cannot afford another iteration with fixed costs')
            return {'status': 'budget_exceeded'}
        
        # Add fixed cost
        print(f'Adding ${self.config.fixed_cost} as a fixed iteration cost')
        self.total_cost += self.config.fixed_cost
        
        # Get iteration budget
        iteration_budget = get_iteration_cost(iteration=self.current_iteration, cost_type = self.config.iteration_cost_type)
        
        # Initialize water molecule (filler)
        self.water_mol = initialize_water_mol(
            self.candidate_df,
            self.config.smiles_column,
            self.config.target_column,
            self.current_iteration,
            self.config.fp_length
        )
        
        # Run Bayesian Optimization
        bo_start = time.time()
        
        # if self.current_iteration == 0:
        #     print('Initializing optimizer...')
        #     self.optimizer.initialize_optimizer()
        
        print('Suggesting next batch of molecules...')
        self.iteration_results = self.optimizer.suggest_batch(
            n_suggestions=self.config.bo_points,
            diversity_weight=0.4
        )
        
        bo_elapsed = time.time() - bo_start
        print(f'Bayesian Optimizer elapsed time: {bo_elapsed:.2f}s')
        
        # Record uncertainties
        uncertainties = self.iteration_results['Uncertainty'].tolist()
        self.total_uncertainties.extend(uncertainties[-self.config.bo_points:])
        self.total_iterations.extend([self.current_iteration] * len(uncertainties[-self.config.bo_points:]))
        
        # Assign iteration and clean results
        self.iteration_results.loc[:, 'Iteration'] = self.current_iteration
        self.iteration_results.dropna(subset=[self.config.price_column, 'Activity_Uncertainty'], inplace=True)
        
        # Accumulate results
        self.all_results = pd.concat([self.all_results, self.iteration_results])
        
        # Sample random baseline
        self._sample_random_baseline()
        
        # Save intermediate checkpoints
        self._save_iteration_checkpoints()
        
        iteration_elapsed = time.time() - iteration_start
        self.timers[f'iteration_{self.current_iteration}'] = {
            'total': iteration_elapsed,
            'bo': bo_elapsed
        }
        
        return {
            'status': 'success',
            'iteration': self.current_iteration,
            'bo_results': self.iteration_results,
            'random_results': self.sampled_random_set,
            'water_mol': self.water_mol,
            'iteration_budget': iteration_budget,
            'elapsed_time': iteration_elapsed
        }
    
    def _sample_random_baseline(self):
        """Sample random baseline set for comparison."""
        print('Sampling random baseline...')
        
        self.random_selection_df, self.sampled_random_set = get_samples(
            self.random_selection_df,
            samples=self.config.random_oversample,
            seed=self.config.seed
        )
        
        self.sampled_random_set.dropna(subset=[self.config.price_column], inplace=True)
        self.sampled_random_set.loc[:, 'Iteration'] = self.current_iteration
        
        # Add predicted activity from RF
        feature_cols = [f'pos_{i+1}' for i in range(self.config.fp_length)]
        if(self.config.activity_predictor == 'forest'):
            try:
                self.sampled_random_set['Predicted_Activity'] = self.random_rf.predict_proba(self.sampled_random_set[feature_cols].values)[:, 1]
            except:
                ## Catch the cases with no positive values
                self.sampled_random_set['Predicted_Activity'] = self.random_rf.predict_proba(self.sampled_random_set[feature_cols].values)[:, 0]
        elif(self.config.activity_predictor == 'chemprop'):
            self.sampled_random_set['Predicted_Activity'] = self.chemprop_model.predict(self.sampled_random_set)
        # Accumulate
        self.all_sampled_random = pd.concat([self.all_sampled_random, self.sampled_random_set])
    
    def _save_iteration_checkpoints(self):
        """Save iteration results to checkpoint directory."""
        print('Saving iteration checkpoints...')
        
        # Save BO results (for API querying)
        self.iteration_results.to_csv(
            os.path.join(self.checkpoint_dir, 'stage1_bo_results.csv'), index=False
        )
        
        # Save random results (for API querying)
        self.sampled_random_set.to_csv(
            os.path.join(self.checkpoint_dir, 'stage1_random_results.csv'), index=False
        )
        
        # Save accumulated results
        self.all_results.to_csv(
            os.path.join(self.checkpoint_dir, 'all_results.csv'), index=False
        )
        
        self.all_sampled_random.to_csv(
            os.path.join(self.checkpoint_dir, 'all_sampled_random.csv'), index=False
        )
        
        # Save uncertainties
        pd.DataFrame({
            'Uncertainties': self.total_uncertainties,
            'Iteration': self.total_iterations
        }).to_csv(os.path.join(self.checkpoint_dir, 'total_uncertainties.csv'), index=False)
        
        # Save updated random selection set
        self.random_selection_df.to_csv(
            os.path.join(self.checkpoint_dir, 'all_random_selection.csv'), index=False
        )
        
        # Save water mol
        self.water_mol.to_csv(
            os.path.join(self.checkpoint_dir, 'water_mol.csv'), index=False
        )
        
        # Save current cost
        pd.DataFrame({'cost': [self.total_cost]}).to_csv(
            os.path.join(self.checkpoint_dir, 'total_cost.csv'), index=False
        )
        
        # Note: Don't update iteration state here - Stage 2 will do that after completing
    
    def save_optimizer(self):
        """Save optimizer state."""
        self.optimizer.save_model(os.path.join(self.checkpoint_dir, 'optimizer.joblib'))
    
    def get_results_for_api(self) -> tuple:
        """
        Get results that need to be sent to API for pricing.
        
        Returns:
            tuple: (bo_results DataFrame, random_results DataFrame)
        """
        return self.iteration_results.copy(), self.sampled_random_set.copy()
    
    def get_timers(self) -> dict:
        """Get timing information."""
        return self.timers


def run_stage1(checkpoint_dir: str) -> dict:
    """
    Convenience function to run Stage 1.
    
    Args:
        checkpoint_dir: Path to checkpoint directory
        
    Returns:
        dict: Stage 1 results
    """
    runner = Stage1Runner(checkpoint_dir)
    runner.load_checkpoint()
    
    if not runner.can_continue():
        return {'status': 'budget_exhausted'}
    
    return runner.run_iteration()


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Run Stage 1 - Bayesian Optimization')
    parser.add_argument('--checkpoint_dir', required=True, help='Checkpoint directory')
    args = parser.parse_args()
    
    result = run_stage1(args.checkpoint_dir)
    
    print("\n=== Stage 1 Complete ===")
    print(f"Status: {result.get('status')}")
    if result.get('status') == 'success':
        print(f"Iteration: {result.get('iteration')}")
        print(f"BO Results: {len(result.get('bo_results', []))} molecules")
        print(f"Random Results: {len(result.get('random_results', []))} molecules")
        print(f"Elapsed time: {result.get('elapsed_time', 0):.2f}s")
