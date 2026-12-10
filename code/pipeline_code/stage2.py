"""
Stage 2 - Filtering and Selection Algorithms

This module handles the second stage of each iteration:
- Filtering candidates using various algorithms (bandit, knapsack, random, greedy)
- Budget-aware and budget-unaware selection
- Updating optimizer and MAB with selected molecules
- Saving final iteration results

Supports multiple Stage 2 algorithms:
- bandit: Multi-Armed Bandit selection
- knapsack: 0/1 Knapsack optimization
- random: Random selection baseline
- greedy_cost: Greedy by cost
- greedy_activity: Greedy by predicted activity
"""

import os
import time
import csv
import pandas as pd
import numpy as np

# Local imports
from BatchedBO import BatchedBayesianOptimizer
from MultiArmedBandit import MultiArmedBandit
from pipeline_utils import randomly_select_by_cost, get_train_target, get_iteration_cost
from knapsack_utils import knapsack, multi_objective_knapsack
from config import PipelineConfig


class Stage2Runner:
    """
    Handles Stage 2: Filtering and final selection of molecules.
    
    This class:
    1. Loads Stage 1 results and priced data
    2. Applies the selected filtering algorithm
    3. Updates optimizer and other models
    4. Saves final iteration results
    """
    
    def __init__(self, checkpoint_dir: str):
        """
        Initialize Stage 2 runner.
        
        Args:
            checkpoint_dir: Path to checkpoint directory
        """
        self.checkpoint_dir = checkpoint_dir
        
        # Load configuration
        self.config = PipelineConfig.load(os.path.join(checkpoint_dir, 'config.json'))
        
        # State variables
        self.optimizer = None
        self.mab = None
        self.current_iteration = 0
        self.total_cost = 0
        
        # Input data
        self.priced_bo_results = None
        self.priced_random_results = None
        self.water_mol = None
        
        # Results
        self.stage2_results = None
        self.secondary_results = None  # For knapsack/random that produce multiple outputs
        self.pos_retrieved = []
        
        # Accumulated results (will be loaded/saved per stage2 type)
        self.all_stage2_results = pd.DataFrame()
        self.all_secondary_results = pd.DataFrame()
        self.all_tertiary_results = pd.DataFrame()
        
        # Training data for model updates
        self.training_fp = None
        self.train_x = None
        self.train_y = None
        
        # Timing
        self.timers = {}
        
    def load_checkpoint(self):
        """Load necessary data from checkpoint directory."""
        print('Loading Stage 2 checkpoint data...')
        
        # Load optimizer
        self.optimizer = BatchedBayesianOptimizer.load_model(
            os.path.join(self.checkpoint_dir, 'optimizer.joblib')
        )
        
        # Load MAB if stage2 is bandit
        if self.config.stage2 == 'bandit':
            mab_path = os.path.join(self.checkpoint_dir, 'mab.joblib')
            if os.path.exists(mab_path):
                self.mab = MultiArmedBandit.load_model(mab_path)
        
        # Load iteration state
        iteration_state = pd.read_csv(os.path.join(self.checkpoint_dir, 'iteration_state.csv'))
        self.current_iteration = iteration_state['current_iteration'].values[0]
        
        # Load total cost
        cost_df = pd.read_csv(os.path.join(self.checkpoint_dir, 'total_cost.csv'))
        self.total_cost = cost_df['cost'].values[0]
        
        # Load water mol
        self.water_mol = pd.read_csv(os.path.join(self.checkpoint_dir, 'water_mol.csv'))
        
        # Load training data for model updates
        self.training_fp = pd.read_csv(os.path.join(self.checkpoint_dir, 'training_data.csv'))
        self.train_x = pd.read_csv(os.path.join(self.checkpoint_dir, 'train_x.csv'))
        self.train_y = pd.read_csv(os.path.join(self.checkpoint_dir, 'train_y.csv'))['train_y'].values
        
        # Load pos_retrieved if exists
        pos_path = os.path.join(self.checkpoint_dir, 'pos_retrieved.csv')
        if os.path.exists(pos_path) and os.path.getsize(pos_path) > 0:
            with open(pos_path, 'r') as f:
                reader = csv.reader(f)
                self.pos_retrieved = [row for row in reader]
        
        # Load accumulated stage2 results based on stage2 type
        self._load_accumulated_results()
        
        print(f'Loaded Stage 2 checkpoint. Iteration: {self.current_iteration}')
    
    def _load_accumulated_results(self):
        """Load accumulated results based on stage2 type."""
        stage2 = self.config.stage2
        
        def safe_read_csv(path):
            """Safely read CSV, returning empty DataFrame if file is empty or invalid."""
            if os.path.exists(path):
                try:
                    df = pd.read_csv(path)
                    if len(df) > 0:
                        return df
                except (pd.errors.EmptyDataError, pd.errors.ParserError):
                    pass
            return pd.DataFrame()
        
        if stage2 == 'bandit':
            self.all_stage2_results = safe_read_csv(
                os.path.join(self.checkpoint_dir, 'all_bandit.csv')
            )
                
        elif stage2 == 'knapsack':
            self.all_stage2_results = safe_read_csv(
                os.path.join(self.checkpoint_dir, 'all_bo_knapsack.csv')
            )
            self.all_secondary_results = safe_read_csv(
                os.path.join(self.checkpoint_dir, 'all_bo_knapsack_no_diversity.csv')
            )
            self.all_tertiary_results = safe_read_csv(
                os.path.join(self.checkpoint_dir, 'all_rand_knapsack.csv')
            )
                
        elif stage2 == 'random':
            self.all_stage2_results = safe_read_csv(
                os.path.join(self.checkpoint_dir, 'all_bo_random.csv')
            )
            self.all_secondary_results = safe_read_csv(
                os.path.join(self.checkpoint_dir, 'all_double_random.csv')
            )
                
        elif stage2 in ['greedy_cost', 'greedy_activity']:
            self.all_stage2_results = safe_read_csv(
                os.path.join(self.checkpoint_dir, 'all_greedy.csv')
            )
    
    def _update_training_data(self, selected_molecules: pd.DataFrame, update_optimizer: bool = True):
        """
        Update training data with newly selected molecules and retrain models.
        
        This is the critical feedback step in the active learning loop:
        - Selected molecules' true labels are "revealed" (from simulation)
        - Training set is augmented with these new labeled examples
        - Models are retrained on the expanded training set
        
        Args:
            selected_molecules: DataFrame of molecules selected this iteration
            update_optimizer: Whether to update the optimizer's RF (default True)
        """
        print('Updating training data with selected molecules...')
        
        # Filter out water molecules (they have no real data)
        real_molecules = selected_molecules[
            selected_molecules[self.config.smiles_column] != 'O'
        ].copy()
        
        if len(real_molecules) == 0:
            print('No real molecules to add to training set')
            return
        
        # Add selected molecules to training set
        self.training_fp = pd.concat([self.training_fp, real_molecules], ignore_index=True)
        
        # Update train_x and train_y
        feature_cols = [f'pos_{i+1}' for i in range(self.config.fp_length)]
        self.train_x = self.training_fp[feature_cols]
        self.train_y = self.training_fp[self.config.target_column].values
        
        # Retrain the optimizer's internal RF if requested
        if update_optimizer:
            print('Retraining optimizer RF...')
            self.optimizer.update_rf()
        
        # Save updated training data to checkpoint
        self.training_fp.to_csv(
            os.path.join(self.checkpoint_dir, 'training_data.csv'), index=False
        )
        self.train_x.to_csv(
            os.path.join(self.checkpoint_dir, 'train_x.csv'), index=False
        )
        pd.DataFrame({'train_y': self.train_y}).to_csv(
            os.path.join(self.checkpoint_dir, 'train_y.csv'), index=False
        )
        
        print(f'Training set size: {len(self.training_fp)} (added {len(real_molecules)} molecules)')
    
    def _reload_state(self):
        """Reload state from checkpoint files for checkpoint resumption."""
        # Reload iteration state
        iteration_state = pd.read_csv(os.path.join(self.checkpoint_dir, 'iteration_state.csv'))
        self.current_iteration = iteration_state['current_iteration'].values[0]
        
        # Reload total cost
        cost_df = pd.read_csv(os.path.join(self.checkpoint_dir, 'total_cost.csv'))
        self.total_cost = cost_df['cost'].values[0]
        
        # Reload optimizer
        self.optimizer = BatchedBayesianOptimizer.load_model(
            os.path.join(self.checkpoint_dir, 'optimizer.joblib')
        )
        
        # Reload MAB if using bandit
        if self.config.stage2 == 'bandit':
            mab_path = os.path.join(self.checkpoint_dir, 'mab.joblib')
            if os.path.exists(mab_path):
                self.mab = MultiArmedBandit.load_model(mab_path)
        
        # Reload training data
        self.training_fp = pd.read_csv(os.path.join(self.checkpoint_dir, 'training_data.csv'))
        self.train_x = pd.read_csv(os.path.join(self.checkpoint_dir, 'train_x.csv'))
        self.train_y = pd.read_csv(os.path.join(self.checkpoint_dir, 'train_y.csv'))['train_y'].values
        
        # Reload water mol
        water_path = os.path.join(self.checkpoint_dir, 'water_mol.csv')
        if os.path.exists(water_path):
            self.water_mol = pd.read_csv(water_path)
        
        # Reload accumulated results
        self._load_accumulated_results()
    
    def load_priced_data(self, bo_results: pd.DataFrame = None, random_results: pd.DataFrame = None):
        """
        Load priced data either from files or from provided DataFrames.
        
        Args:
            bo_results: Optional DataFrame with priced BO results
            random_results: Optional DataFrame with priced random results
        """
        if bo_results is not None:
            self.priced_bo_results = bo_results
        else:
            # Load from checkpoint (expecting API results to be saved here)
            path = os.path.join(self.checkpoint_dir, 'priced_bo_results.csv')
            if os.path.exists(path):
                self.priced_bo_results = pd.read_csv(path)
            else:
                # Fallback to stage1 results if no separate priced file
                self.priced_bo_results = pd.read_csv(
                    os.path.join(self.checkpoint_dir, 'stage1_bo_results.csv')
                )
        
        if random_results is not None:
            self.priced_random_results = random_results
        else:
            path = os.path.join(self.checkpoint_dir, 'priced_random_results.csv')
            if os.path.exists(path):
                self.priced_random_results = pd.read_csv(path)
            else:
                self.priced_random_results = pd.read_csv(
                    os.path.join(self.checkpoint_dir, 'stage1_random_results.csv')
                )
        
        # Clean NaN prices
        self.priced_bo_results.dropna(subset=[self.config.price_column], inplace=True)
        self.priced_random_results.dropna(subset=[self.config.price_column], inplace=True)
    
    def run_iteration(self) -> dict:
        """
        Run Stage 2 for current iteration.
        
        Returns:
            dict: Results including selected molecules and metadata
        """
        # Reload state from checkpoint (for checkpoint resumption scenarios)
        self._reload_state()
        
        print(f'\n{"="*50}')
        print(f'Stage 2 ({self.config.stage2}) - Iteration {self.current_iteration}')
        print(f'{"="*50}')
        
        iteration_start = time.time()
        
        # Get iteration budget
        iteration_budget = get_iteration_cost(iteration=self.current_iteration, cost_type = self.config.iteration_cost_type)
        
        # Route to appropriate algorithm
        if self.config.stage2 == 'bandit':
            if self.config.budget_aware:
                result = self._run_bandit(iteration_budget)
            else:
                result = self._run_bandit_unaware()
                
        elif self.config.stage2 == 'knapsack':
            result = self._run_knapsack(iteration_budget)
            
        elif self.config.stage2 == 'random':
            result = self._run_random(iteration_budget)
            
        elif self.config.stage2 == 'greedy_cost':
            result = self._run_greedy_cost(iteration_budget)
            
        elif self.config.stage2 == 'greedy_activity':
            result = self._run_greedy_activity(iteration_budget)
            
        else:
            raise ValueError(f"Unknown stage2 method: {self.config.stage2}")
        
        # Save checkpoints
        self._save_iteration_checkpoints()
        
        # Increment iteration counter
        self.current_iteration += 1
        self._save_iteration_state()
        
        elapsed = time.time() - iteration_start
        self.timers[f'stage2_iteration_{self.current_iteration - 1}'] = elapsed
        
        result['elapsed_time'] = elapsed
        return result
    
    def _filter_by_budget(self, df: pd.DataFrame, iteration_budget: float, 
                          sort_by: str = None, ascending: bool = True) -> pd.DataFrame:
        """
        Filter DataFrame to fit within budget constraints.
        
        Args:
            df: DataFrame to filter
            iteration_budget: Budget for this iteration (excluding fixed cost)
            sort_by: Column to sort by before filtering
            ascending: Sort order
            
        Returns:
            Filtered DataFrame
        """
        if sort_by:
            sorted_df = df.sort_values(by=sort_by, ascending=ascending)
        else:
            sorted_df = df.sort_values(by=self.config.price_column, ascending=True)
        
        # First check iteration budget
        available_budget = iteration_budget - self.config.fixed_cost
        mask = sorted_df[self.config.price_column].cumsum() <= available_budget
        chosen = sorted_df.loc[mask]
        
        # Then check total budget constraint
        if chosen[self.config.price_column].sum() + self.total_cost > self.config.budget:
            remaining_budget = self.config.budget - self.total_cost
            mask = sorted_df[self.config.price_column].cumsum() <= remaining_budget
            chosen = sorted_df.loc[mask]
        
        return df.loc[df.index.isin(chosen.index)]
    
    def _add_water_mols(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add water molecules to fill plate if needed."""
        if len(df) < self.config.plate_size:
            print(f'Adding {self.config.plate_size - len(df)} water molecules...')
            water_df = pd.concat([self.water_mol] * (self.config.plate_size - len(df)), ignore_index=True)
            df = pd.concat([df, water_df])
        return df.reset_index(drop=True)
    
    def _run_bandit(self, iteration_budget: float) -> dict:
        """Run budget-aware multi-armed bandit selection."""
        print('Running Multi-Armed Bandit (budget-aware)...')
        
        # Update MAB with new results
        self.mab.update_dataframe(self.priced_bo_results)
        
        # Run bandit
        bandit_results = self.mab.run_bandit(current_iteration=self.current_iteration)
        print(f'Bandit returned {len(bandit_results)} molecules')
        
        # Filter by budget
        bandit_results = self._filter_by_budget(bandit_results, iteration_budget)
        bandit_results = bandit_results[:self.config.plate_size]
        
        # Update optimizer with selected molecules
        print('Updating optimizer...')
        self.optimizer.update_with_selected_subset(selected_molecules=bandit_results)
        self.mab.update_bandit(update_frame=bandit_results, true_column=self.config.target_column)
        
        # Update training data with selected molecules (for checkpoint persistence)
        self._update_training_data(bandit_results, update_optimizer=False)
        
        # Add water mols if needed
        bandit_results = self._add_water_mols(bandit_results)
        
        # Update cost and accumulate results
        self.total_cost += bandit_results[self.config.price_column].sum()
        self.all_stage2_results = pd.concat([self.all_stage2_results, bandit_results])
        
        # Record positives retrieved
        pos_count = sum(bandit_results[self.config.target_column])
        self.pos_retrieved.append([pos_count])
        
        self.stage2_results = bandit_results
        
        return {
            'status': 'success',
            'method': 'bandit',
            'selected': bandit_results,
            'positives_retrieved': pos_count,
            'cost': bandit_results[self.config.price_column].sum()
        }
    
    def _run_bandit_unaware(self) -> dict:
        """Run budget-unaware multi-armed bandit selection."""
        print('Running Multi-Armed Bandit (budget-unaware)...')
        
        # Update MAB with new results
        self.mab.update_dataframe(self.priced_bo_results)
        
        # Run bandit
        bandit_results = self.mab.run_bandit(current_iteration=self.current_iteration)
        
        # Sort by predicted activity and take top plate_size
        bandit_results = bandit_results.sort_values(by=['Predicted_Activity'], ascending=False)
        bandit_results = bandit_results[:self.config.plate_size]
        
        # Update optimizer
        self.optimizer.update_with_selected_subset(selected_molecules=bandit_results)
        self.mab.update_bandit(update_frame=bandit_results, true_column=self.config.target_column)
        
        # Update training data with selected molecules (for checkpoint persistence)
        self._update_training_data(bandit_results, update_optimizer=False)
        
        # Update cost
        self.total_cost += bandit_results[self.config.price_column].sum()
        self.all_stage2_results = pd.concat([self.all_stage2_results, bandit_results])
        
        pos_count = sum(bandit_results[self.config.target_column])
        self.pos_retrieved.append([pos_count])
        
        self.stage2_results = bandit_results
        
        return {
            'status': 'success',
            'method': 'bandit_unaware',
            'selected': bandit_results,
            'positives_retrieved': pos_count,
            'cost': bandit_results[self.config.price_column].sum()
        }
    
    def _run_knapsack(self, iteration_budget: float, no_div=True) -> dict:
        """Run knapsack optimization."""
        print('Running Knapsack optimization...')
        knapsack_start = time.time()
        
        # Get values for knapsack
        activity = list(self.priced_bo_results['Activity_Uncertainty'])
        diversity = list(self.priced_bo_results['Diversity'])
        costs = list(self.priced_bo_results[self.config.price_column])
        
        budget_for_knapsack = iteration_budget - self.config.fixed_cost
        
        # === Knapsack without diversity ===
        max_value_no_div, selected_no_div = knapsack(activity, costs, budget_for_knapsack)
        results_no_diversity = self.priced_bo_results.iloc[selected_no_div]
        results_no_diversity = self._filter_by_budget(results_no_diversity, iteration_budget)
        results_no_diversity = results_no_diversity[:self.config.plate_size]
        # Update optimizer before adding water mols
        if(no_div == True):
            self.optimizer.update_with_selected_subset(selected_molecules=results_no_diversity)

        results_no_diversity = self._add_water_mols(results_no_diversity)
        
        # === Multi-objective knapsack with diversity ===
        max_value, selected_items, _ = multi_objective_knapsack(
            [activity, diversity], costs, budget_for_knapsack
        )
        results_with_diversity = self.priced_bo_results.iloc[selected_items]
        results_with_diversity = self._filter_by_budget(results_with_diversity, iteration_budget)
        results_with_diversity = results_with_diversity[:self.config.plate_size]
        
        # Update optimizer before adding water mols
        if(no_div == False):
            self.optimizer.update_with_selected_subset(selected_molecules=results_with_diversity)
        
        # Update training data with selected molecules (for checkpoint persistence)
        self._update_training_data(results_with_diversity, update_optimizer=False)
        
        results_with_diversity = self._add_water_mols(results_with_diversity)
        
        # === Random + Knapsack baselines ===
        rand_activity = list(self.priced_random_results.get('Predicted_Activity', 
                            self.priced_random_results.get('Activity_Uncertainty', [0]*len(self.priced_random_results))))
        rand_diversity = list(self.priced_random_results.get('Diversity', [0]*len(self.priced_random_results)))
        rand_costs = list(self.priced_random_results[self.config.price_column])
        
        # Run knapsack on random set too if we have enough data
        if len(rand_activity) > 0 and len(rand_costs) > 0:
            rand_max, rand_selected = knapsack(rand_activity, rand_costs, budget_for_knapsack)
            rand_knap_results = self.priced_random_results.iloc[rand_selected] if len(rand_selected) > 0 else pd.DataFrame()
        else:
            rand_knap_results = pd.DataFrame()
        
        # Update costs - take max of all methods
        max_cost = max(
            results_no_diversity[self.config.price_column].sum(),
            results_with_diversity[self.config.price_column].sum()
        )
        self.total_cost += max_cost
        
        # Accumulate results
        self.all_stage2_results = pd.concat([self.all_stage2_results, results_with_diversity])
        self.all_secondary_results = pd.concat([self.all_secondary_results, results_no_diversity])
        self.all_tertiary_results = pd.concat([self.all_tertiary_results, rand_knap_results])
        
        # Record positives
        pos_tuple = (
            sum(results_with_diversity[self.config.target_column]),
            sum(results_no_diversity[self.config.target_column])
        )
        self.pos_retrieved.append(list(pos_tuple))
        
        self.stage2_results = results_with_diversity
        self.secondary_results = results_no_diversity
        
        print(f'Knapsack elapsed time: {time.time() - knapsack_start:.2f}s')
        
        return {
            'status': 'success',
            'method': 'knapsack',
            'selected_with_diversity': results_with_diversity,
            'selected_no_diversity': results_no_diversity,
            'positives_retrieved': pos_tuple,
            'cost': max_cost
        }
    
    def _run_random(self, iteration_budget: float) -> dict:
        """Run random baseline selection."""
        print('Running Random baselines...')
        
        # === BO + Random selection ===
        bo_random = self.priced_bo_results.sample(
            n=min(self.config.plate_size, len(self.priced_bo_results)),
            random_state=self.config.seed
        )
        bo_random = self._filter_by_budget(bo_random, iteration_budget)
        bo_random = bo_random[:self.config.plate_size]
        
        # Update optimizer
        self.optimizer.update_with_selected_subset(selected_molecules=bo_random)
        
        # Update training data with selected molecules (for checkpoint persistence)
        self._update_training_data(bo_random, update_optimizer=False)
        
        bo_random = self._add_water_mols(bo_random)
        
        # === Double Random baseline ===
        double_random = randomly_select_by_cost(
            self.priced_random_results, 
            self.config.budget, 
            seed=self.config.seed
        )
        double_random = self._filter_by_budget(double_random, iteration_budget)
        double_random = double_random[:self.config.plate_size]
        double_random = self._add_water_mols(double_random)
        
        # Update costs
        max_cost = max(
            bo_random[self.config.price_column].sum(),
            double_random[self.config.price_column].sum()
        )
        self.total_cost += max_cost
        
        # Accumulate results
        self.all_stage2_results = pd.concat([self.all_stage2_results, bo_random])
        self.all_secondary_results = pd.concat([self.all_secondary_results, double_random])
        
        # Record positives
        pos_tuple = (
            sum(bo_random[self.config.target_column]),
            sum(double_random[self.config.target_column])
        )
        self.pos_retrieved.append(list(pos_tuple))
        
        self.stage2_results = bo_random
        self.secondary_results = double_random
        
        return {
            'status': 'success',
            'method': 'random',
            'selected_bo_random': bo_random,
            'selected_double_random': double_random,
            'positives_retrieved': pos_tuple,
            'cost': max_cost
        }
    
    def _run_greedy_cost(self, iteration_budget: float) -> dict:
        """Run greedy by cost selection."""
        print('Running Greedy (by cost)...')
        
        # Sort by price (cheapest first)
        greedy_results = self.priced_bo_results.sort_values(
            by=[self.config.price_column], ascending=True
        )
        greedy_results = greedy_results[:self.config.plate_size]
        greedy_results = self._filter_by_budget(
            greedy_results, iteration_budget, 
            sort_by=self.config.price_column, ascending=True
        )
        
        # Update optimizer
        self.optimizer.update_with_selected_subset(selected_molecules=greedy_results)
        
        # Update training data with selected molecules (for checkpoint persistence)
        self._update_training_data(greedy_results, update_optimizer=False)
        
        greedy_results = self._add_water_mols(greedy_results)
        
        # Update cost
        self.total_cost += greedy_results[self.config.price_column].sum()
        self.all_stage2_results = pd.concat([self.all_stage2_results, greedy_results])
        
        pos_count = sum(greedy_results[self.config.target_column])
        self.pos_retrieved.append([pos_count])
        
        self.stage2_results = greedy_results
        
        return {
            'status': 'success',
            'method': 'greedy_cost',
            'selected': greedy_results,
            'positives_retrieved': pos_count,
            'cost': greedy_results[self.config.price_column].sum()
        }
    
    def _run_greedy_activity(self, iteration_budget: float) -> dict:
        """Run greedy by activity selection."""
        print('Running Greedy (by activity)...')
        
        # Sort by activity (highest first)
        greedy_results = self.priced_bo_results.sort_values(
            by=['Activity_Uncertainty'], ascending=False
        )
        greedy_results = greedy_results[:self.config.plate_size]
        
        # Filter by budget but maintain activity ordering for selection
        sorted_for_budget = greedy_results.sort_values(
            by=['Activity_Uncertainty', self.config.price_column],
            ascending=[False, True]
        )
        mask = sorted_for_budget[self.config.price_column].cumsum() <= (iteration_budget - self.config.fixed_cost)
        chosen = sorted_for_budget.loc[mask]
        
        # Check total budget
        if chosen[self.config.price_column].sum() + self.total_cost > self.config.budget:
            remaining = self.config.budget - self.total_cost
            mask = sorted_for_budget[self.config.price_column].cumsum() <= remaining
            chosen = sorted_for_budget.loc[mask]
        
        greedy_results = greedy_results.loc[greedy_results.index.isin(chosen.index)]
        
        # Update optimizer
        self.optimizer.update_with_selected_subset(selected_molecules=greedy_results)
        
        # Update training data with selected molecules (for checkpoint persistence)
        self._update_training_data(greedy_results, update_optimizer=False)
        
        greedy_results = self._add_water_mols(greedy_results)
        
        # Update cost
        self.total_cost += greedy_results[self.config.price_column].sum()
        self.all_stage2_results = pd.concat([self.all_stage2_results, greedy_results])
        
        pos_count = sum(greedy_results[self.config.target_column])
        self.pos_retrieved.append([pos_count])
        
        self.stage2_results = greedy_results
        
        return {
            'status': 'success',
            'method': 'greedy_activity',
            'selected': greedy_results,
            'positives_retrieved': pos_count,
            'cost': greedy_results[self.config.price_column].sum()
        }
    
    def _save_iteration_checkpoints(self):
        """Save Stage 2 results to checkpoint directory."""
        print('Saving Stage 2 checkpoints...')
        
        stage2 = self.config.stage2
        
        # Save based on stage2 type
        if stage2 == 'bandit':
            self.all_stage2_results.to_csv(
                os.path.join(self.checkpoint_dir, 'all_bandit.csv'), index=False
            )
            self.mab.save_model(os.path.join(self.checkpoint_dir, 'mab.joblib'))
            
        elif stage2 == 'knapsack':
            self.all_stage2_results.to_csv(
                os.path.join(self.checkpoint_dir, 'all_bo_knapsack.csv'), index=False
            )
            self.all_secondary_results.to_csv(
                os.path.join(self.checkpoint_dir, 'all_bo_knapsack_no_diversity.csv'), index=False
            )
            self.all_tertiary_results.to_csv(
                os.path.join(self.checkpoint_dir, 'all_rand_knapsack.csv'), index=False
            )
            
        elif stage2 == 'random':
            self.all_stage2_results.to_csv(
                os.path.join(self.checkpoint_dir, 'all_bo_random.csv'), index=False
            )
            self.all_secondary_results.to_csv(
                os.path.join(self.checkpoint_dir, 'all_double_random.csv'), index=False
            )
            
        elif stage2 in ['greedy_cost', 'greedy_activity']:
            self.all_stage2_results.to_csv(
                os.path.join(self.checkpoint_dir, 'all_greedy.csv'), index=False
            )
        
        # Save optimizer
        self.optimizer.save_model(os.path.join(self.checkpoint_dir, 'optimizer.joblib'))
        
        # Save cost
        pd.DataFrame({'cost': [self.total_cost]}).to_csv(
            os.path.join(self.checkpoint_dir, 'total_cost.csv'), index=False
        )
        
        # Save pos_retrieved
        with open(os.path.join(self.checkpoint_dir, 'pos_retrieved.csv'), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerows(self.pos_retrieved)
        
        print(f'Total cost after iteration: {self.total_cost}')
    
    def _save_iteration_state(self):
        """Save current iteration counter."""
        pd.DataFrame({'current_iteration': [self.current_iteration]}).to_csv(
            os.path.join(self.checkpoint_dir, 'iteration_state.csv'), index=False
        )


def run_stage2(checkpoint_dir: str, 
               priced_bo_results: pd.DataFrame = None,
               priced_random_results: pd.DataFrame = None) -> dict:
    """
    Convenience function to run Stage 2.
    
    Args:
        checkpoint_dir: Path to checkpoint directory
        priced_bo_results: Optional DataFrame with priced BO results
        priced_random_results: Optional DataFrame with priced random results
        
    Returns:
        dict: Stage 2 results
    """
    runner = Stage2Runner(checkpoint_dir)
    runner.load_checkpoint()
    runner.load_priced_data(priced_bo_results, priced_random_results)
    return runner.run_iteration()


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Run Stage 2 - Filtering')
    parser.add_argument('--checkpoint_dir', required=True, help='Checkpoint directory')
    parser.add_argument('--priced_bo', required=False, help='Path to priced BO results CSV')
    parser.add_argument('--priced_random', required=False, help='Path to priced random results CSV')
    args = parser.parse_args()
    
    bo_results = None
    random_results = None
    
    if args.priced_bo:
        bo_results = pd.read_csv(args.priced_bo)
    if args.priced_random:
        random_results = pd.read_csv(args.priced_random)
    
    result = run_stage2(args.checkpoint_dir, bo_results, random_results)
    
    print("\n=== Stage 2 Complete ===")
    print(f"Status: {result.get('status')}")
    print(f"Method: {result.get('method')}")
    print(f"Cost: {result.get('cost', 0):.2f}")
    print(f"Elapsed time: {result.get('elapsed_time', 0):.2f}s")
