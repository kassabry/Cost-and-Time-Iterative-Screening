"""
Initialize Experiment - Data preparation, encoding, clustering, and optimizer initialization.

This module handles the first phase of the pipeline:
- Data loading and sampling
- Fingerprint encoding
- Diversity set initialization
- Dataset clustering
- Optimizer initialization
- Checkpoint file creation

The outputs are saved to the checkpoint directory for subsequent stages.
"""

import os
import time
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
import torch
from rdkit.Chem import rdFingerprintGenerator
from rdkit import DataStructs, Chem
from rdkit.ML.Cluster import Butina
import sys

# Local imports - adjust these based on your actual module locations
from BatchedBO import BatchedBayesianOptimizer
from MultiArmedBandit import MultiArmedBandit
from pipeline_utils import (
    smiles_to_fp, 
    string_to_dataframe_row, 
    sample_known_targets,
    sample_known_targets_frac,
    sample_diversity_simulation,
    get_train_target,
    combine_into_fp_df
)
from config import PipelineConfig, load_external_data
from chemprop_wrapper import ChempropObject


class ExperimentInitializer:
    """
    Handles all initialization steps for the molecular optimization experiment.
    
    This class prepares all data and models needed for Stage 1 and Stage 2,
    saving everything to a checkpoint directory.
    """
    
    def __init__(self, config: PipelineConfig):
        """
        Initialize the experiment setup.
        
        Args:
            config: PipelineConfig object with all configuration parameters
        """
        self.config = config
        self.checkpoint_dir = config.checkpoint_dir
        
        # Ensure checkpoint directory exists
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        # Data containers
        self.dataframe = None
        self.fingerprint_df = None
        self.training_fp = None
        self.optimizer_initialization_fps = None
        self.train_x = None
        self.train_y = None

        self.FINGERPRINT_COLS = [f'pos_{i}' for i in range(1, 1025)]
        
        # External data
        self.training_data = None
        self.diversity_data = None
        
        # Models
        self.optimizer = None
        self.mab = None
        self.random_rf = None
        self.chemprop_model = None
        
        # Timing
        self.timers = {}
        
    def run(self) -> dict:
        """
        Execute all initialization steps.
        
        Returns:
            dict: Summary of initialization including paths to checkpoint files
        """
        start_time = time.time()
        
        # Save seed first
        self._save_seed()
        
        # Load external data if provided
        self._load_external_data()
        
        # Load and sample main dataset
        self._load_and_sample_data()
        
        # Convert to fingerprints
        if(set(self.FINGERPRINT_COLS).issubset(self.dataframe)):
            print('Skipping fingerprint encoding... ')
            self.fingerprint_df = self.dataframe
        else:
            self._encode_fingerprints()
        
        # Prepare training set
        self._prepare_training_set()
        
        # Initialize diversity set -- Not needed since I merged LifeChem and sets
        #self._initialize_diversity_set()
        
        # Cluster the dataset
        if('Cluster' in self.fingerprint_df.columns):
            print('Skipping Clustering...')
            self.timers['clustering_time'] = 0
        else:
            self._cluster_dataset()

        # Initialize random forest for random baseline
        if(self.config.activity_predictor == 'forest'):
            self._initialize_random_rf()
        elif(self.config.activity_predictor == 'chemprop'):
            self._initialize_chemprop()
        
        # Initialize optimizer
        self._initialize_optimizer()
        
        # Initialize multi-armed bandit if needed
        if self.config.stage2 == 'bandit':
            self._initialize_bandit()
        
        # Save all checkpoint files
        self._save_checkpoints()
        
        self.timers['total_initialization_time'] = time.time() - start_time
        
        return self._get_summary()
    
    def _save_seed(self):
        """Save seed to checkpoint directory."""
        pd.DataFrame([self.config.seed], columns=['seed']).to_csv(
            os.path.join(self.checkpoint_dir, 'seed.csv'), index=False
        )
    
    def _load_external_data(self):
        """Load training and diversity data if provided."""
        self.training_data, self.diversity_data = load_external_data(self.config)
        
    def _load_and_sample_data(self):
        """Load main dataset and sample if necessary."""
        print('Loading and sampling dataset...')
        self.dataframe = pd.read_csv(self.config.filename, header=0)
        
        # Calculate actual sample sizes
        num_samples = self.config.num_samples
        num_pos_samples = self.config.num_pos_samples
        
        if num_samples <= 1.0:
            num_samples = int(num_samples * len(self.dataframe))
        else:
            num_samples = int(num_samples)
            
        if num_pos_samples <= 1.0:
            num_pos_samples = int(num_pos_samples * len(self.dataframe[self.dataframe[self.config.target_column] == 1.0]))
        else:
            num_pos_samples = int(num_pos_samples)

        # print(f'Sample amount: {num_samples} | Length of Dataframe: {len(self.dataframe)}')
        # print(f'Postive Samples: {num_pos_samples} | {self.config.num_pos_samples}' )
        
        # Sample the dataset
        if num_samples != len(self.dataframe) and num_samples > 1.0:
            self.dataframe = sample_known_targets(
                self.dataframe, 
                self.config.target_column, 
                batch_size=num_samples,
                replacement=num_pos_samples, 
                random_seed=self.config.seed
            )
        elif num_samples != len(self.dataframe) and num_samples <= 1.0:
            self.dataframe = sample_known_targets_frac(
                self.dataframe, 
                self.config.target_column,
                sample_percent=num_samples,
                replacement_percent=num_pos_samples, 
                random_seed=self.config.seed
            )
        else:
            self.dataframe = self.dataframe.sample(frac=1, random_state=self.config.seed).reset_index(drop=True)
        
        # Store actual sample sizes for checkpointing
        self._num_samples = num_samples
        self._num_pos_samples = num_pos_samples
        
    def _encode_fingerprints(self):
        """Convert SMILES to molecular fingerprints."""
        print('Encoding fingerprints...')
        fp_start = time.time()
        
        self.fingerprint_df = pd.DataFrame()
        
        if 'Fingerprints' in self.dataframe.columns:
            for fin in list(self.dataframe['Fingerprints']):
                self.fingerprint_df = pd.concat([self.fingerprint_df, string_to_dataframe_row(fin)])
        else:
            for fp in smiles_to_fp(self.dataframe, self.config.smiles_column, self.config.fp_length):
                self.fingerprint_df = pd.concat([self.fingerprint_df, string_to_dataframe_row(fp)])
        
        self.fingerprint_df = self.fingerprint_df.apply(pd.to_numeric)
        self.fingerprint_df.reset_index(drop=True, inplace=True)
        dataset_reset = self.dataframe.reset_index(drop=True)
        self.fingerprint_df = pd.concat([self.fingerprint_df, dataset_reset], axis=1)
        # self.fingerprint_df[self.config.target_column] = self.dataframe[self.config.target_column].values
        # self.fingerprint_df[self.config.price_column] = self.dataframe[self.config.price_column].values
        # self.fingerprint_df[self.config.smiles_column] = self.dataframe[self.config.smiles_column].values
        # self.fingerprint_df['vendor'] = self.dataframe['vendor'].values
        # self.fingerprint_df['time_days'] = self.dataframe['time_days'].values
        # self.fingerprint_df.reset_index(drop=True, inplace=True)
        
        self.timers['fingerprint_encoding_time'] = time.time() - fp_start
        print(f'Fingerprint encoding time: {self.timers["fingerprint_encoding_time"]:.2f}s')
        
    def _prepare_training_set(self):
        """Prepare the training set for the optimizer."""
        print('Preparing training set...')
        
        if self.training_data is None:
            # No external training data - sample from main dataset
            num_training_samples = self.config.num_training_samples
            num_training_pos = self.config.num_training_pos
            
            if num_training_samples <= 1.0:
                num_training_samples = int(num_training_samples * len(self.dataframe))
            if num_training_pos <= 1.0:
                num_training_pos = int(num_training_pos * len(self.dataframe[self.dataframe[self.config.target_column] == 1.0]))
            
            self.training_fp = sample_known_targets(
                self.fingerprint_df, 
                self.config.target_column,
                batch_size=num_training_samples,
                replacement=num_training_pos, 
                random_seed=self.config.seed
            )
            self.train_x, self.train_y = get_train_target(
                self.training_fp, 
                self.config.fp_length, 
                self.config.target_column
            )
            
            # Remove training samples from candidate set
            self.fingerprint_df = self.fingerprint_df.drop(self.training_fp.index).reset_index(drop=True)
            
            # Use full training set for optimizer initialization
            self.optimizer_initialization_fps = self.training_fp.sample(frac=1).reset_index(drop=True)
            
        else:
            # Use external training data
            self.optimizer_initialization_fps = combine_into_fp_df(
                self.training_data.sample(frac=1).reset_index(drop=True),
                self.config.smiles_column, 
                self.config.target_column,
                fp_length=self.config.fp_length, 
                calc_smiles=True
            )
            
            self.training_fp = combine_into_fp_df(
                self.training_data, 
                self.config.smiles_column,
                self.config.target_column,
                fp_length=self.config.fp_length, 
                calc_smiles=True
            )
            self.train_x, self.train_y = get_train_target(
                self.training_fp, 
                self.config.fp_length, 
                self.config.target_column
            )
    
    def _initialize_diversity_set(self):
        """Initialize the diversity set (in-house chemicals)."""
        print('Initializing diversity set...')
        
        if self.diversity_data is None:
            # Simulate diversity by sampling from main dataset
            self.fingerprint_df = sample_diversity_simulation(
                self.fingerprint_df,
                self.config.smiles_column,
                self.config.seed,
                self.config.diversity_simulation_percent,
                self.config.diversity_simulation_cost
            )
        else:
            # Use provided diversity data
            self.diversity_data[self.config.price_column] = self.config.diversity_simulation_cost
            self.diversity_data['vendor'] = 'In-house'
            self.diversity_data['time_days'] = 10
            
            diversity_fps = combine_into_fp_df(
                self.diversity_data,
                self.config.smiles_column,
                self.config.target_column,
                fp_length=self.config.fp_length,
                calc_smiles=True
            )
            self.fingerprint_df = pd.concat([diversity_fps, self.fingerprint_df])

    def butina_cluster(self, cutoff=0.35):
        '''Adapted from https://github.com/PatWalters/practical_cheminformatics_tutorials '''
        mol_list = [Chem.MolFromSmiles(smi) for smi in self.fingerprint_df[self.config.smiles_column].values]
        # Create Morgan fingerprint generator with radius 3 and 2048 bits
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
        # Generate fingerprints for all molecules
        fp_list = [generator.GetFingerprint(m) for m in mol_list]
        dists = []
        nfps = len(fp_list)
        for i in range(1, nfps):
            sims = DataStructs.BulkTanimotoSimilarity(fp_list[i], fp_list[:i])
            dists.extend([1-x for x in sims])
        mol_clusters = Butina.ClusterData(dists, nfps, cutoff, isDistData=True)
        cluster_id_list = [0]*nfps
        for idx, cluster in enumerate(mol_clusters, 1):
            for member in cluster:
                cluster_id_list[member] = idx

        return cluster_id_list
    
    def _cluster_dataset(self):
        """Cluster the dataset using KMeans."""
        print('Clustering dataset...')
        cluster_start = time.time()

        if(self.config.clustering_method == 'kmeans'):
        
            feature_cols = [f'pos_{i+1}' for i in range(self.config.fp_length)]
            kmeans = KMeans(
                n_clusters=self.config.num_clusters, 
                random_state=self.config.seed
            ).fit(self.fingerprint_df[feature_cols].values)
            
            self.fingerprint_df['Cluster'] = kmeans.labels_

        elif(self.config.clustering_method == 'bt'):

            self.fingerprint_df['Cluster'] = self.butina_cluster()
        
        self.timers['clustering_time'] = time.time() - cluster_start

    def _get_clusters(self):
        ''' Get number of clusters'''
    
    def _initialize_optimizer(self):
        """Initialize the Bayesian optimizer."""
        print('Initializing Bayesian optimizer...')

        self.optimizer = BatchedBayesianOptimizer(
            candidate_df=self.fingerprint_df,
            feature_columns=[f'pos_{i+1}' for i in range(self.config.fp_length)],
            target_column='Activity_Uncertainty',
            smiles_column=self.config.smiles_column,
            training_data=self.training_fp,
            initialization_data=self.optimizer_initialization_fps,
            true_column=self.config.target_column,
            acquisition_func='ucb',
            pruning=self.config.pruning,
            pruning_amount=self.config.pruning_amount,
            oversampling_amount=self.config.oversample,
            beta=2.0,
            device='cuda' if torch.cuda.is_available() else 'cpu',
            refit_interval=1,
            random_state=self.config.seed,
            chunk_size=500,
            activity_predictor=self.config.activity_predictor
        )
        
        # Train the RF
        if(self.config.activity_predictor == 'forest'):
            print('Training Random Forest...')
            self.optimizer.train_rf(self.train_x.values, self.train_y)
        elif(self.config.activity_predictor == 'chemprop'):
            print('Training the Chemprop Model...')
            self.optimizer.train_chemprop(self.training_fp)

        print('Initializing optimizer observed set...')
        self.optimizer.initialize_optimizer()
    
    def _initialize_random_rf(self):
        """Initialize Random Forest for random baseline comparisons."""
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
        self.chemprop_model.train_model(dataset=self.training_data)
    
    def _initialize_bandit(self):
        """Initialize multi-armed bandit if stage2 is bandit."""
        print('Initializing Multi-Armed Bandit...')
        
        self.mab = MultiArmedBandit(
            candidate_df=self.fingerprint_df,
            clusters=self.config.num_clusters,
            budget=self.config.budget,
            plate_size=self.config.plate_size,
            seed=self.config.seed,
            cluster_column='Cluster',
            activity_column='Activity_Uncertainty',
            fp_length=self.config.fp_length
        )
    
    def _save_checkpoints(self):
        """Save all data to checkpoint directory."""
        print('Saving checkpoints...')
        
        # Save candidate dataset
        self.fingerprint_df.to_csv(
            os.path.join(self.checkpoint_dir, 'new_fingerprints.csv'), index=False
        )
        
        # Save random selection set (copy of candidate set for random baseline)
        self.fingerprint_df.to_csv(
            os.path.join(self.checkpoint_dir, 'all_random_selection.csv'), index=False
        )
        
        # Save training data
        self.training_fp.to_csv(
            os.path.join(self.checkpoint_dir, 'training_data.csv'), index=False
        )
        
        # Save optimizer initialization data
        self.optimizer_initialization_fps.to_csv(
            os.path.join(self.checkpoint_dir, 'optimizer_initialization_data.csv'), index=False
        )
        
        # Save train_x and train_y
        self.train_x.to_csv(
            os.path.join(self.checkpoint_dir, 'train_x.csv'), index=False
        )
        pd.DataFrame({'train_y': self.train_y}).to_csv(
            os.path.join(self.checkpoint_dir, 'train_y.csv'), index=False
        )
        
        # Save config
        self.config.save(os.path.join(self.checkpoint_dir, 'config.json'))
        
        # Note: We don't create empty all_results.csv or all_sampled_random.csv here.
        # Stage 1 will create them when it has actual data.
        # The loading code handles missing files gracefully.
        
        pd.DataFrame({'cost': [0]}).to_csv(os.path.join(self.checkpoint_dir, 'total_cost.csv'), index=False)
        
        # Initialize iteration tracking
        pd.DataFrame({'current_iteration': [0]}).to_csv(
            os.path.join(self.checkpoint_dir, 'iteration_state.csv'), index=False
        )
        
        # Save timers
        pd.DataFrame([self.timers]).to_csv(
            os.path.join(self.checkpoint_dir, 'initialization_timers.csv'), index=False
        )
        
        # Save optimizer
        self.optimizer.save_model(os.path.join(self.checkpoint_dir, 'optimizer.joblib'))
        
        # Save MAB if initialized
        if self.mab is not None:
            self.mab.save_model(os.path.join(self.checkpoint_dir, 'mab.joblib'))
        
        print(f'Checkpoints saved to: {self.checkpoint_dir}')
    
    def _get_summary(self) -> dict:
        """Generate summary of initialization."""
        return {
            'checkpoint_dir': self.checkpoint_dir,
            'num_candidates': len(self.fingerprint_df),
            'num_training_samples': len(self.training_fp),
            'num_clusters': self.config.num_clusters,
            'seed': self.config.seed,
            'timers': self.timers,
            'files_created': os.listdir(self.checkpoint_dir)
        }


def run_initialization(config: PipelineConfig) -> dict:
    """
    Convenience function to run initialization.
    
    Args:
        config: PipelineConfig object
        
    Returns:
        dict: Summary of initialization
    """
    initializer = ExperimentInitializer(config)
    return initializer.run()


if __name__ == '__main__':
    # Allow running initialization standalone
    from config import parse_arguments
    
    config = parse_arguments()
    summary = run_initialization(config)
    
    print("\n=== Initialization Complete ===")
    for key, value in summary.items():
        print(f"{key}: {value}")
