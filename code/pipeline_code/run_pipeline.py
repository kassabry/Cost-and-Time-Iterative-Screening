"""
Run Pipeline - Main orchestrator for the molecular optimization pipeline.

This script ties together all stages:
1. Initialization: Data preparation, encoding, clustering, optimizer setup
2. Stage 1: Bayesian optimization for candidate selection
3. (Optional) API querying for pricing
4. Stage 2: Filtering and final selection

The pipeline can be run:
- End-to-end in a single execution
- Stage-by-stage with checkpointing
- Resumed from any checkpoint


python run_pipeline.py --mode full --filename AID_1671188.csv ^
  --training_data FDA_AID_1671188.csv ^
  --output_directory output/ --checkpoint_dir checkpoints/ ^
  --budget 10000 --bo_points 250 --target_column PUBCHEM_ACTIVITY_OUTCOME ^
  --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES --stage2 knapsack ^
  --api_callback --api_key API-KEY


"""

import os
import sys
import time
import shutil
import pandas as pd
from typing import Optional

from config import PipelineConfig, parse_arguments
from initialize_experiment import ExperimentInitializer, run_initialization
from stage1 import Stage1Runner, run_stage1
from stage2 import Stage2Runner, run_stage2
from pipeline_utils import move_files, validate_prefiltering_loss, get_iteration_cost


class PipelineRunner:
    """
    Main orchestrator for the molecular optimization pipeline.
    
    Manages the complete workflow:
    - Initialization (once at start)
    - Iterative Stage 1 -> Stage 2 loop until budget exhausted
    - Finalization and output organization
    """
    
    def __init__(self, config: PipelineConfig):
        """
        Initialize pipeline runner.
        
        Args:
            config: PipelineConfig with all settings
        """
        self.config = config
        self.checkpoint_dir = config.checkpoint_dir
        
        # Runners for each stage
        self.initializer = None
        self.stage1_runner = None
        self.stage2_runner = None
        
        # State
        self.is_initialized = False
        self.current_iteration = 0
        self.total_cost = 0
        
        # Timing
        self.pipeline_start_time = None
        self.timers = {}
        
    def needs_initialization(self) -> bool:
        """Check if initialization is needed."""
        if not os.path.exists(self.checkpoint_dir):
            return True
        if len(os.listdir(self.checkpoint_dir)) == 0:
            return True
        # Check for key initialization files
        required_files = ['config.json', 'new_fingerprints.csv', 'optimizer.joblib']
        for f in required_files:
            if not os.path.exists(os.path.join(self.checkpoint_dir, f)):
                return True
        return False
    
    def initialize(self) -> dict:
        """
        Run initialization stage.
        
        Returns:
            dict: Initialization summary
        """
        print("\n" + "="*60)
        print("INITIALIZATION STAGE")
        print("="*60)
        
        # Create checkpoint directory if needed
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        # Run initialization
        self.initializer = ExperimentInitializer(self.config)
        summary = self.initializer.run()
        
        self.is_initialized = True
        
        print("\nInitialization complete!")
        print(f"Candidates: {summary['num_candidates']}")
        print(f"Training samples: {summary['num_training_samples']}")
        print(f"Clusters: {summary['num_clusters']}")
        
        return summary
    
    def run_stage1(self) -> dict:
        """
        Run Stage 1 (Bayesian Optimization).
        
        Returns:
            dict: Stage 1 results
        """
        if self.stage1_runner is None:
            self.stage1_runner = Stage1Runner(self.checkpoint_dir)
            self.stage1_runner.load_checkpoint()
        
        return self.stage1_runner.run_iteration()
    
    def run_stage2(self, priced_bo: pd.DataFrame = None, 
                   priced_random: pd.DataFrame = None) -> dict:
        """
        Run Stage 2 (Filtering).
        
        Args:
            priced_bo: Optional priced BO results (if API was called)
            priced_random: Optional priced random results
            
        Returns:
            dict: Stage 2 results
        """
        if self.stage2_runner is None:
            self.stage2_runner = Stage2Runner(self.checkpoint_dir)
            self.stage2_runner.load_checkpoint()
        
        self.stage2_runner.load_priced_data(priced_bo, priced_random)
        return self.stage2_runner.run_iteration()
    
    def can_continue(self) -> bool:
        """Check if another iteration can be run."""
        # Load current cost
        cost_df = pd.read_csv(os.path.join(self.checkpoint_dir, 'total_cost.csv'))
        self.total_cost = cost_df['cost'].values[0]
        
        return (self.total_cost + self.config.minimum_cost + self.config.fixed_cost) < self.config.budget
    
    def check_runtime(self, max_runtime: float = 216000) -> bool:
        """Check if we have runtime remaining (for HPC environments)."""
        if self.pipeline_start_time is None:
            return True
        elapsed = time.perf_counter() - self.pipeline_start_time
        return elapsed < max_runtime
    
    def run_iteration(self, priced_bo: pd.DataFrame = None,
                      priced_random: pd.DataFrame = None) -> dict:
        """
        Run a complete iteration (Stage 1 + Stage 2).
        
        This is useful when running without API in between.
        
        Args:
            priced_bo: Optional priced data (uses Stage 1 output if None)
            priced_random: Optional priced random data
            
        Returns:
            dict: Combined results from both stages
        """
        # Run Stage 1
        stage1_result = self.run_stage1()
        
        if stage1_result.get('status') != 'success':
            return stage1_result
        
        # Use Stage 1 output as input to Stage 2 if no priced data provided
        if priced_bo is None:
            priced_bo = stage1_result['bo_results']
        if priced_random is None:
            priced_random = stage1_result['random_results']
        
        # Run Stage 2
        stage2_result = self.run_stage2(priced_bo, priced_random)
        
        return {
            'status': 'success',
            'iteration': stage1_result.get('iteration'),
            'stage1': stage1_result,
            'stage2': stage2_result
        }
    
    def run_full_pipeline(self, api_callback=None) -> dict:
        """
        Run the complete pipeline from start to finish.
        
        Args:
            api_callback: Optional function(bo_df, random_df) -> (priced_bo, priced_random)
                         Called between Stage 1 and Stage 2 to get prices.
                         If None, Stage 1 results are used directly.
        
        Returns:
            dict: Final pipeline results
        """
        self.pipeline_start_time = time.perf_counter()
        
        print("\n" + "="*60)
        print("MOLECULAR OPTIMIZATION PIPELINE")
        print("="*60)
        print(f"Stage 2 Method: {self.config.stage2}")
        print(f"Budget: {self.config.budget}")
        print(f"Budget Aware: {self.config.budget_aware}")
        print("="*60)
        
        # Check if we need initialization
        if self.needs_initialization():
            self.initialize()
        else:
            print("\nResuming from checkpoint...")
            # Load current state
            iteration_state = pd.read_csv(os.path.join(self.checkpoint_dir, 'iteration_state.csv'))
            self.current_iteration = iteration_state['current_iteration'].values[0]
            print(f"Current iteration: {self.current_iteration}")
        
        # Main optimization loop
        iteration_count = 0
        while self.can_continue():
            # Check runtime
            if not self.check_runtime():
                print("Runtime limit approaching - exiting for checkpointing")
                sys.exit(85)  # HTCondor checkpoint exit code
            
            print(f"\n{'='*60}")
            print(f"ITERATION {self.current_iteration}")
            print(f"{'='*60}")
            print(f'Iteration Budget: {get_iteration_cost(self.current_iteration, self.config.iteration_cost_type)}')
            
            # Run Stage 1
            stage1_result = self.run_stage1()
            
            if stage1_result.get('status') != 'success':
                print(f"Stage 1 ended: {stage1_result.get('status')}")
                break
            
            # Get prices via API callback if provided
            if api_callback is not None:
                print("\nCalling API for pricing...")
                bo_results = stage1_result['bo_results']
                random_results = stage1_result['random_results']
                priced_bo, priced_random = api_callback(bo_results, random_results)

                # With --api_missing drop, nothing may remain purchasable. Stop here:
                # handing an empty frame to Stage 2 crashes deep inside the selectors
                # (e.g. MultiArmedBandit.__init__ -> max() on an empty cluster list).
                if priced_bo is None or priced_bo[self.config.price_column].notna().sum() == 0:
                    print('No molecules could be priced by the API this iteration - '
                          'stopping (candidate pool exhausted or all lookups failed).')
                    break
            else:
                # Use existing prices
                priced_bo = stage1_result['bo_results']
                priced_random = stage1_result['random_results']
            
            # Run Stage 2
            stage2_result = self.run_stage2(priced_bo, priced_random)
            
            if stage2_result.get('status') != 'success':
                print(f"Stage 2 ended: {stage2_result.get('status')}")
                break
            
            # Update iteration counter
            iteration_state = pd.read_csv(os.path.join(self.checkpoint_dir, 'iteration_state.csv'))
            self.current_iteration = iteration_state['current_iteration'].values[0]
            
            # Update cost
            cost_df = pd.read_csv(os.path.join(self.checkpoint_dir, 'total_cost.csv'))
            self.total_cost = cost_df['cost'].values[0]
            
            print(f"\nIteration complete. Total cost: {self.total_cost:.2f}")
            
            iteration_count += 1
        
        # Finalization
        total_time = time.perf_counter() - self.pipeline_start_time
        
        print("\n" + "="*60)
        print("PIPELINE COMPLETE")
        print("="*60)
        print(f"Total iterations: {iteration_count}")
        print(f"Final cost: {self.total_cost:.2f}")
        print(f"Total time: {total_time:.2f}s")
        
        # Run validation
        #self._run_validation()
        
        # Move files to output directory
        self._finalize_output()
        
        return {
            'status': 'complete',
            'iterations': iteration_count,
            'total_cost': self.total_cost,
            'total_time': total_time
        }
    
    def _run_validation(self):
        """Run validation on the final model."""
        print("\nRunning validation...")
        try:
            from BatchedBO import BatchedBayesianOptimizer
            optimizer = BatchedBayesianOptimizer.load_model(
                os.path.join(self.checkpoint_dir, 'optimizer.joblib')
            )
            recall_rf, recall_nn = validate_prefiltering_loss(optimizer, n_test=1000)
            print(f"Validation complete. RF recall: {recall_rf:.2%}, NN recall: {recall_nn:.2%}")
        except Exception as e:
            print(f"Validation skipped: {e}")
    
    def _finalize_output(self):
        """Organize output files."""
        print("\nFinalizing output...")
        
        stage2 = self.config.stage2
        budget_aware = self.config.budget_aware
        output_base = self.config.output_directory.rstrip('/')
        # Create output directory
        if budget_aware:
            output_dir = f"{output_base}_{stage2}/"
        else:
            output_dir = f"{output_base}_{stage2}_unaware/"
        
        final_output = os.path.join(output_dir, stage2 if budget_aware else f"{stage2}_unaware")
        os.makedirs(final_output, exist_ok=True)
        
        # Move files
        print(f"Moving files to: {final_output}")
        move_files(self.checkpoint_dir, final_output)
        
        # Save final results with clear names
        #all_results = pd.read_csv(os.path.join(self.checkpoint_dir, 'all_results.csv'))
        #all_results.to_csv(os.path.join(final_output, 'bo_selected_points.csv'), index=False)
        
        # Rename stage2 results based on type
        stage2_file_map = {
            'bandit': 'all_bandit.csv',
            'knapsack': 'all_bo_knapsack.csv',
            'random': 'all_bo_random.csv',
            'greedy_cost': 'all_greedy.csv',
            'greedy_activity': 'all_greedy.csv'
        }
        
        src_file = os.path.join(self.checkpoint_dir, stage2_file_map.get(stage2, ''))
        if os.path.exists(src_file):
            dst_name = f'bo_{stage2}_selected_points.csv'
            shutil.copy(src_file, os.path.join(final_output, dst_name))
        
        print(f"Output files: {os.listdir(final_output)}")
        
        # Optionally remove checkpoint directory
        os.rmdir(self.checkpoint_dir) 


def build_api_callback(args, config: PipelineConfig):
    """
    Build the Stage1 -> Stage2 pricing callback from CLI args, or return None.

    The key is never read from a default: it comes from --api_key or, if that is
    not given, the CHEMSPACE_API_KEY environment variable. That keeps the same
    contract as api_wrapper.sh, where the key is a required argument.
    """
    if not args.api_callback:
        return None

    from api_pricing import make_chemspace_callback

    api_key = args.api_key or os.environ.get('CHEMSPACE_API_KEY')
    if not api_key:
        raise ValueError('--api_callback requires --api_key or the CHEMSPACE_API_KEY '
                         'environment variable (the key is never hardcoded)')

    return make_chemspace_callback(
        api_key=api_key,
        checkpoint_dir=config.checkpoint_dir,
        smiles_column=config.smiles_column,
        price_column=config.price_column,
        pack_mg=args.api_pack_mg,
        prefer_in_stock=args.api_prefer_in_stock,
        missing=args.api_missing,
        categories=tuple(c.strip() for c in args.api_categories.split(',') if c.strip()),
        price_random=args.api_price_random,
        api_code_dir=args.api_code_dir,
        diversity_cost=config.diversity_simulation_cost,
        sleep=args.api_sleep,
    )


def run_pipeline_full(config: PipelineConfig, api_callback=None) -> dict:
    """
    Convenience function to run the complete pipeline.
    
    Args:
        config: PipelineConfig object
        api_callback: Optional pricing callback
        
    Returns:
        dict: Pipeline results
    """
    runner = PipelineRunner(config)
    return runner.run_full_pipeline(api_callback)

# python run_pipeline.py --mode full --filename ../../data/main_data/non_fda/AID_1454.csv --output_directory 1454_2818_0 --training_data ../../data/main_data/fda/FDA_AID_1454.csv --num_samples 5000 --num_pos_samples 1.0 --seed 2818 --budget 10000 --bo_points 250 --target_column PUBCHEM_ACTIVITY_OUTCOME --stage2 knapsack --checkpoint_dir checkpoints_1454_2818_0_knapsack/ --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES 

def run_pipeline_staged():
    """
    Run pipeline in staged mode from command line.
    
    Usage:
        python run_pipeline.py --mode init --checkpoint_dir /path/to/checkpoint ...
        python run_pipeline.py --mode stage1 --checkpoint_dir /path/to/checkpoint
        python run_pipeline.py --mode stage2 --checkpoint_dir /path/to/checkpoint
        python run_pipeline.py --mode full --checkpoint_dir /path/to/checkpoint ...
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Molecular Optimization Pipeline')
    parser.add_argument('--mode', required=True, 
                       choices=['init', 'stage1', 'stage2', 'full', 'iteration'],
                       help='Pipeline mode to run')
    
    # Add all standard arguments for init/full modes
    parser.add_argument('--filename', required=False, help='Path to input data file')
    parser.add_argument('--output_directory', required=False, help='Output directory')
    parser.add_argument('--checkpoint_dir', required=True, help='Checkpoint directory')
    parser.add_argument('--budget', required=False, help='Total budget')
    parser.add_argument('--target_column', required=False, help='Target column name')
    parser.add_argument('--stage2', required=False, help='Stage 2 filtering method')
    parser.add_argument('--config', required=False, help='Path to config.json file.')
    
    # Optional arguments
    parser.add_argument('--num_samples', default=1.0, type=float)
    parser.add_argument('--num_pos_samples', default=1.0, type=float)
    parser.add_argument('--seed', default=None)
    parser.add_argument('--fp_length', default=1024, type=int)
    parser.add_argument('--smiles_column', default='SMILES')
    parser.add_argument('--num_clusters', default=100, type=int)
    parser.add_argument('--clustering_method', choices=['kmeans', 'bt'] ,default='kmeans', type=str)
    parser.add_argument('--bo_points', default=500, type=int)
    parser.add_argument('--iterations', default=25, type=int)
    parser.add_argument('--budget_aware', default='True')
    parser.add_argument('--plate_size', default=80, type=int)
    parser.add_argument('--fixed_cost', default=250, type=int)
    parser.add_argument('--iteration_cost_type', default='varied', choices=['varied', 'uniform', 'total'])
    parser.add_argument('--training_data', default='None')
    parser.add_argument('--diversity_data', default='None')
    parser.add_argument('--oversample', default=500, type=int)
    parser.add_argument('--random_oversample', default=250, type=int)
    parser.add_argument('--pruning', default='False')
    parser.add_argument('--pruning_amount', default=15000, type=int)
    parser.add_argument('--activity_predictor', required=False, choices=['forest', 'chemprop'], default='forest')

    # API pricing between Stage 1 and Stage 2
    parser.add_argument('--api_callback', action='store_true',
                        help='Query the Chemspace API for live prices between Stage 1 and Stage 2')
    parser.add_argument('--api_key', required=False, default=None,
                        help='Chemspace API key (or set CHEMSPACE_API_KEY); required with --api_callback')
    parser.add_argument('--api_pack_mg', required=False, default=None, type=float,
                        help='Pack size in mg to price. Default: each molecule\'s smallest available pack')
    parser.add_argument('--api_prefer_in_stock', action='store_true',
                        help='Prefer in-stock (CSSS) offers over make-on-demand when both exist')
    parser.add_argument('--api_missing', default='drop', choices=['drop', 'keep'],
                        help="Molecules the API cannot price: 'drop' (NaN, excluded by Stage 2) or 'keep' dataset price")
    parser.add_argument('--api_categories', default='CSSS,CSMS',
                        help='Chemspace categories to accept (default CSSS,CSMS)')
    parser.add_argument('--api_price_random', action='store_true',
                        help='Also price the random baseline set (doubles API calls per iteration)')
    parser.add_argument('--api_code_dir', default=None,
                        help='Directory holding chemspace_api.py (default ../api_code)')
    parser.add_argument('--api_sleep', required=False, default=None, type=float,
                        help='Seconds between API requests (default 1.5 = 40 req/min, the '
                             'documented Chemspace limit). Lower only if your key allows more.')
    
    # Stage 2 specific
    parser.add_argument('--priced_bo', required=False, help='Path to priced BO results')
    parser.add_argument('--priced_random', required=False, help='Path to priced random results')
    
    args = parser.parse_args()
    
    mode = args.mode
    
    if mode == 'init':
        # Need full config
        if not args.filename or not args.budget or not args.target_column or not args.stage2:
            parser.error("init mode requires --filename, --budget, --target_column, --stage2")
        
        from config import str_to_bool
        
        config = PipelineConfig(
            filename=args.filename,
            output_directory=args.output_directory or '.',
            checkpoint_dir=args.checkpoint_dir,
            budget=int(args.budget) if args.budget.lower() != 'none' else 100000000,
            target_column=args.target_column,
            stage2=args.stage2,
            num_samples=args.num_samples,
            num_pos_samples=args.num_pos_samples,
            seed=args.seed,
            fp_length=args.fp_length,
            smiles_column=args.smiles_column,
            num_clusters=args.num_clusters,
            clustering_method=args.clustering_method, 
            bo_points=args.bo_points,
            iterations=args.iterations,
            budget_aware=str_to_bool(args.budget_aware),
            plate_size=args.plate_size,
            fixed_cost=args.fixed_cost,
            iteration_cost_type=args.iteration_cost_type,  
            training_data_path=args.training_data,
            diversity_data_path=args.diversity_data,
            oversample=args.oversample,
            random_oversample=args.random_oversample,
            pruning=str_to_bool(args.pruning),
            pruning_amount=args.pruning_amount,
            activity_predictor=args.activity_predictor
        )
        
        summary = run_initialization(config)
        print("\n=== Initialization Complete ===")
        for key, value in summary.items():
            print(f"{key}: {value}")
            
    elif mode == 'stage1':
        result = run_stage1(args.checkpoint_dir)
        print("\n=== Stage 1 Complete ===")
        print(f"Status: {result.get('status')}")
        
    elif mode == 'stage2':
        priced_bo = None
        priced_random = None
        
        if args.priced_bo:
            priced_bo = pd.read_csv(args.priced_bo)
        if args.priced_random:
            priced_random = pd.read_csv(args.priced_random)
            
        result = run_stage2(args.checkpoint_dir, priced_bo, priced_random)
        print("\n=== Stage 2 Complete ===")
        print(f"Status: {result.get('status')}")
        print(f"Method: {result.get('method')}")
        
    elif mode == 'iteration':
        # Run one complete iteration (Stage 1 + Stage 2)
        stage1_runner = Stage1Runner(args.checkpoint_dir)
        stage1_runner.load_checkpoint()
        
        if not stage1_runner.can_continue():
            print("Budget exhausted")
            sys.exit(0)
            
        stage1_result = stage1_runner.run_iteration()
        
        if stage1_result.get('status') == 'success':
            # Load priced data if provided, otherwise use stage1 output
            priced_bo = pd.read_csv(args.priced_bo) if args.priced_bo else stage1_result['bo_results']
            priced_random = pd.read_csv(args.priced_random) if args.priced_random else stage1_result['random_results']

            # --api_callback prices the Stage 1 output before Stage 2 sees it
            api_callback = build_api_callback(args, stage1_runner.config)
            if api_callback is not None:
                priced_bo, priced_random = api_callback(priced_bo, priced_random)
                price_col = stage1_runner.config.price_column
                if priced_bo is None or priced_bo[price_col].notna().sum() == 0:
                    print('No molecules could be priced by the API - stopping this iteration.')
                    sys.exit(0)
            
            stage2_result = run_stage2(args.checkpoint_dir, priced_bo, priced_random)
            print(f"\n=== Iteration Complete ===")
            print(f"Stage 2 method: {stage2_result.get('method')}")
            print(f"Cost this iteration: {stage2_result.get('cost', 0):.2f}")
            
    elif mode == 'full':
        # Need full config for fresh start
        if not os.path.exists(os.path.join(args.checkpoint_dir, 'config.json')):
            if not args.filename or not args.budget or not args.target_column or not args.stage2:
                parser.error("full mode requires --filename, --budget, --target_column, --stage2 for new runs")
            
            from config import str_to_bool
            
            config = PipelineConfig(
                filename=args.filename,
                output_directory=args.output_directory or '.',
                checkpoint_dir=args.checkpoint_dir,
                budget=int(args.budget) if args.budget.lower() != 'none' else 100000000,
                target_column=args.target_column,
                stage2=args.stage2,
                num_samples=args.num_samples,
                num_pos_samples=args.num_pos_samples,
                seed=args.seed,
                fp_length=args.fp_length,
                smiles_column=args.smiles_column,
                num_clusters=args.num_clusters,
                clustering_method=args.clustering_method, 
                bo_points=args.bo_points,
                iterations=args.iterations,
                budget_aware=str_to_bool(args.budget_aware),
                plate_size=args.plate_size,
                fixed_cost=args.fixed_cost,
                iteration_cost_type=args.iteration_cost_type,
                training_data_path=args.training_data,
                diversity_data_path=args.diversity_data,
                oversample=args.oversample,
                random_oversample=args.random_oversample,
                pruning=str_to_bool(args.pruning),
                pruning_amount=args.pruning_amount,
                activity_predictor=args.activity_predictor,
            )
        else:
            config = PipelineConfig.load(os.path.join(args.checkpoint_dir, 'config.json'))
        
        api_callback = build_api_callback(args, config)
        result = run_pipeline_full(config, api_callback=api_callback)
        print(f"\n=== Pipeline Complete ===")
        print(f"Iterations: {result.get('iterations')}")
        print(f"Total cost: {result.get('total_cost', 0):.2f}")


if __name__ == '__main__':
    run_pipeline_staged()
