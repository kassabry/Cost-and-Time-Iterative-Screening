"""
Configuration management for the molecular optimization pipeline.
Handles argument parsing, configuration loading/saving, and parameter validation.
"""

import argparse
import json
import os
import random
import pandas as pd
from dataclasses import dataclass, field, asdict
from typing import Optional, Union


def str_to_bool(value: str) -> bool:
    """Convert string to boolean."""
    return value.lower() in ('true', '1', 'yes', 'on')


@dataclass
class PipelineConfig:
    """Configuration container for the entire pipeline."""
    
    # File paths
    filename: str = ''
    output_directory: str = ''
    checkpoint_dir: str = ''
    training_data_path: str = 'None'
    diversity_data_path: str = 'None'
    
    # Sampling parameters
    num_samples: float = 1.0
    num_pos_samples: float = 1.0
    num_training_samples: float = 0.05
    num_training_pos: float = 0.05
    
    # Model parameters
    seed: Optional[int] = None
    fp_length: int = 1024
    smiles_column: str = 'SMILES'
    target_column: str = 'Keck_Pria_AS_Retest'
    price_column: str = 'priceUsd'
    num_clusters: int = 100
    clustering_method: str = 'kmeans'
    
    # Optimization parameters
    bo_points: int = 500
    oversample: int = 500
    random_oversample: int = 250
    iterations: int = 25
    
    # Budget parameters
    budget: int = 200000
    budget_aware: bool = True
    plate_size: int = 80
    fixed_cost: int = 250
    iteration_cost_type: str = 'varied' ## Options: ['varied', 'uniform', 'total']
    
    # Stage 2 selection
    stage2: str = 'bandit'
    
    # Pruning parameters
    pruning: bool = False
    pruning_amount: int = 10000

    # Predictor parameters
    activity_predictor: str = 'forest'
    
    # Diversity simulation
    #assay_type: str = 'FP'
    diversity_simulation_percent: float = 0.2
    diversity_simulation_cost: int = 3
    
    # Runtime parameters
    end_iteration: int = 50
    job_id: int = 0
    process_id: int = 0
    
    # Derived/computed fields (not from args)
    minimum_cost: int = field(default=3, init=False)
    
    def __post_init__(self):
        """Post-initialization processing."""
        self.minimum_cost = self.diversity_simulation_cost
        
        # Handle seed
        if self.seed is None or str(self.seed).lower() == 'random':
            self.seed = random.randint(1, 10000000)
        else:
            self.seed = int(self.seed)
    
    def save(self, filepath: str):
        """Save configuration to JSON file."""
        with open(filepath, 'w') as f:
            json.dump(asdict(self), f, indent=2)
    
    @classmethod
    def load(cls, filepath: str) -> 'PipelineConfig':
        """Load configuration from JSON file."""
        from dataclasses import fields
        
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        # Filter out fields that have init=False (computed fields)
        init_field_names = {f.name for f in fields(cls) if f.init}
        filtered_data = {k: v for k, v in data.items() if k in init_field_names}
        
        return cls(**filtered_data)
    
    def validate(self):
        """Validate configuration parameters."""
        if not os.path.exists(self.filename):
            raise FileNotFoundError(f"Data file not found: {self.filename}")
        
        if self.stage2 not in ['bandit', 'knapsack', 'random', 'greedy_cost', 'greedy_activity']:
            raise ValueError(f"Invalid stage2 method: {self.stage2}")
        
        if self.budget <= 0:
            raise ValueError("Budget must be positive")
        
        if self.bo_points <= 0:
            raise ValueError("bo_points must be positive")


def parse_arguments() -> PipelineConfig:
    """Parse command line arguments and return a PipelineConfig object."""
    
    parser = argparse.ArgumentParser(description='Molecular Optimization Pipeline')
    
    # Required arguments
    parser.add_argument('--filename', required=True, help='Path to input data file')
    parser.add_argument('--output_directory', required=True, help='Output directory')
    parser.add_argument('--checkpoint_dir', required=True, help='Checkpoint directory')
    parser.add_argument('--budget', required=True, help='Total budget')
    parser.add_argument('--target_column', required=True, help='Target column name')
    parser.add_argument('--stage2', required=True, help='Stage 2 filtering method')
    
    # Optional arguments - sampling
    parser.add_argument('--num_samples', default=1.0, type=float)
    parser.add_argument('--num_pos_samples', default=1.0, type=float)
    parser.add_argument('--num_training_samples', default=0.05, type=float)
    parser.add_argument('--num_training_pos', default=0.05, type=float)
    
    # Optional arguments - model
    parser.add_argument('--seed', default=None)
    parser.add_argument('--fp_length', default=1024, type=int)
    parser.add_argument('--smiles_column', default='SMILES')
    parser.add_argument('--num_clusters', default=100, type=int)
    parser.add_argument('--clustering_method', default='kmeans', type='str')
    
    # Optional arguments - optimization
    parser.add_argument('--bo_points', default=500, type=int)
    parser.add_argument('--oversample', default=500, type=int)
    parser.add_argument('--random_oversample', default=250, type=int)
    parser.add_argument('--iterations', default=25, type=int)
    
    # Optional arguments - budget
    parser.add_argument('--budget_aware', default='True')
    parser.add_argument('--plate_size', default=80, type=int)
    parser.add_argument('--fixed_cost', default=250, type=int)
    parser.add_argument('--iteration_cost_type', default='varied', type=str)
    
    # Optional arguments - predictor
    parser.add_argument('--activity_predictor', default='forest', type=str)

    # Optional arguments - pruning
    parser.add_argument('--pruning', default='False')
    parser.add_argument('--pruning_amount', default=10000, type=int)
    
    # Optional arguments - data paths
    parser.add_argument('--training_data', default='None')
    parser.add_argument('--diversity_data', default='None')
    
    # Optional arguments - runtime
    parser.add_argument('--end_iteration', default=50, type=int)
    parser.add_argument('--job_id', default=0, type=int)
    parser.add_argument('--process_id', default=0, type=int)

    # Optional arguments  - assay information
    #parser.add_argument('--assay_type', default='FP')
    
    args = parser.parse_args()

    #minimum_cost = 3 ## Change to a function to call based on assay type
    
    # Handle budget
    if str(args.budget).lower() == 'none':
        budget = 100000000  # Large number for unlimited budget
    else:
        budget = int(args.budget)
    
    # Create config object
    config = PipelineConfig(
        filename=args.filename,
        output_directory=args.output_directory,
        checkpoint_dir=args.checkpoint_dir,
        training_data_path=args.training_data,
        diversity_data_path=args.diversity_data,
        num_samples=float(args.num_samples),
        num_pos_samples=float(args.num_pos_samples),
        num_training_samples=float(args.num_training_samples),
        num_training_pos=float(args.num_training_pos),
        seed=args.seed,
        fp_length=args.fp_length,
        smiles_column=args.smiles_column,
        target_column=args.target_column,
        num_clusters=args.num_clusters,
        clustering_method=args.clustering_method, 
        bo_points=args.bo_points,
        oversample=args.oversample,
        random_oversample=args.random_oversample,
        iterations=args.iterations,
        budget=budget,
        budget_aware=str_to_bool(args.budget_aware),
        plate_size=args.plate_size,
        fixed_cost=args.fixed_cost,
        iteration_cost_type=args.iteration_cost_type,
        stage2=args.stage2,
        pruning=str_to_bool(args.pruning),
        pruning_amount=args.pruning_amount,
        activity_predictor=args.activity_predictor,
        end_iteration=args.end_iteration,
        job_id=args.job_id,
        process_id=args.process_id
        #assay_type = args.assay_type,
        #minimum_cost = minimum_cost, 
    )
    
    return config


def load_external_data(config: PipelineConfig) -> tuple:
    """Load training data and diversity data if provided.
    
    Returns:
        tuple: (training_data DataFrame or None, diversity_data DataFrame or None)
    """
    training_data = None
    diversity_data = None
    
    if config.training_data_path != 'None' and os.path.exists(config.training_data_path):
        training_data = pd.read_csv(config.training_data_path, header=0)
    
    if config.diversity_data_path != 'None' and os.path.exists(config.diversity_data_path):
        diversity_data = pd.read_csv(config.diversity_data_path, header=0)
    
    return training_data, diversity_data
