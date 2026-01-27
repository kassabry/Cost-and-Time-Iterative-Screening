import numpy as np
import pandas as pd
import torch
from botorch.models.fully_bayesian import SaasFullyBayesianSingleTaskGP
from botorch.fit import fit_fully_bayesian_model_nuts
from botorch.acquisition import UpperConfidenceBound, ExpectedImprovement
from botorch.optim import optimize_acqf
from botorch.models import SingleTaskGP
from botorch.fit import fit_gpytorch_mll
from gpytorch.mlls import ExactMarginalLogLikelihood
from sklearn.ensemble import RandomForestClassifier
from typing import Optional, Tuple, List, Union
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from joblib import dump, load
from collections import Counter

class BayesianOptimizer:
    def __init__(self, 
                 candidate_df: pd.DataFrame,
                 feature_columns: List[str],
                 target_column: str,
                 true_column: str,
                 training_data: pd.DataFrame, 
                 smiles_column: str = 'SMILES', 
                 diversity_column: str = 'Diversity',
                 acquisition_func: str = 'ucb',
                 fingerprint_length: int = 1024,
                 xi: float = 0.01,
                 beta: float = 2.0,
                 device: str = 'cpu',
                 refit_interval: int = 1,  # Refit model every N iterations
                 random_state: Optional[int] = None):
        '''
        Bayesian Optimizer using SAASBO from BoTorch.
        
        Parameters:
        - candidate_df: DataFrame containing all possible candidate points
        - feature_columns: List of column names to use as features
        - target_column: Name of column containing target values
        - acquisition_func: 'ei' for expected improvement or 'ucb' for upper confidence bound
        - xi: Exploration parameter for EI
        - beta: Exploration parameter for UCB
        - device: 'cpu' or 'cuda' for GPU acceleration
        - refit_interval: Refit SAASBO model every N iterations (1 = every iteration)
        - random_state: Random seed for reproducibility
        '''
        self.candidate_df = candidate_df.copy()
        self.feature_columns = feature_columns
        self.target_column = target_column
        self.smiles_column = smiles_column
        self.true_column = true_column
        self.diversity_column = diversity_column
        self.fingerprint_length = fingerprint_length
        self.mol_index_column = 'Observed_Index'

        self.training_data = training_data
        
        self.acquisition_func = acquisition_func
        self.xi = xi
        self.beta = beta
        self.device = torch.device(device)
        self.refit_interval = refit_interval
        self.iterations_since_fit = 0
        self.random_state = random_state
        self.rng = np.random.RandomState(random_state)
        self.rf = RandomForestClassifier(n_estimators=8000, max_features='log2', 
                                        min_samples_leaf=1, class_weight='balanced')

        self.fpgen = AllChem.GetRDKitFPGenerator(fpSize=fingerprint_length)
        
        # Initialize tracking attributes
        self.observed_df = pd.DataFrame(columns=candidate_df.columns)
        self.iteration_observed_df = pd.DataFrame(columns=candidate_df.columns)
        self.representative_df = pd.DataFrame(columns=candidate_df.columns)

        self.uncertainties = []
        self.model = None  # SAASBO model
        
        # Set random seeds for reproducibility
        if random_state is not None:
            torch.manual_seed(random_state)
            np.random.seed(random_state)
        
    def save_model(self, filepath, compress: int = 3) -> None:
        '''Save the current state of the optimizer to a file using joblib.'''
        state = {
            'candidate_df': self.candidate_df,
            'feature_columns': self.feature_columns,
            'target_column': self.target_column,
            'smiles_column': self.smiles_column,
            'true_column': self.true_column,
            'training_data': self.training_data,
            'diversity_column': self.diversity_column,
            'fingerprint_length': self.fingerprint_length,
            'acquisition_func': self.acquisition_func,
            'xi': self.xi,
            'beta': self.beta,
            'random_state': self.random_state,
            'rf': self.rf,
            'observed_df': self.observed_df,
            'uncertainties': self.uncertainties,
            'model_state': self.model.state_dict() if self.model is not None else None,
        }
        dump(state, filepath, compress=compress)

    @classmethod
    def load_model(cls, filepath) -> 'BayesianOptimizer':
        '''Load an optimizer from a saved file.'''
        state = load(filepath)
        
        optimizer = cls(
            candidate_df=state['candidate_df'],
            feature_columns=state['feature_columns'],
            target_column=state['target_column'],
            smiles_column=state['smiles_column'],
            true_column=state['true_column'],
            training_data=state['training_data'],
            diversity_column=state['diversity_column'],
            fingerprint_length=state['fingerprint_length'],
            acquisition_func=state['acquisition_func'],
            xi=state['xi'],
            beta=state.get('beta', 2.0),
            random_state=state['random_state']
        )
        
        optimizer.observed_df = state['observed_df']
        optimizer.uncertainties = state['uncertainties']
        optimizer.fpgen = AllChem.GetRDKitFPGenerator(fpSize=state['fingerprint_length'])
        optimizer.rf = state['rf']
        
        # Restore model state if it exists
        if state['model_state'] is not None and len(optimizer.observed_df) > 0:
            optimizer.fit_saasbo()
            optimizer.model.load_state_dict(state['model_state'])
        
        optimizer.rng = np.random.RandomState(state['random_state'])
        
        return optimizer
    
    def initialize_random(self, n_samples: int = 5) -> None:
        '''Initialize with random samples from the candidate DataFrame.'''
        if n_samples <= 0:
            raise ValueError('n_samples must be positive')
        if n_samples > len(self.candidate_df):
            raise ValueError('n_samples cannot exceed available candidates')
            
        initial_samples = self.candidate_df.sample(n_samples, random_state=self.rng)
        self.observed_df = initial_samples.copy()
        
    def initialize_with_data(self, observed_data: pd.DataFrame) -> None:
        '''Initialize with specific observed data.'''
        if not all(col in observed_data.columns for col in self.candidate_df.columns):
            raise ValueError('Observed data must contain same columns as candidate data')
        self.observed_df = observed_data.copy()

    def fit_fast_gp(self) -> None:
        """Fit a standard GP with MLE - much faster than MCMC."""
        if len(self.observed_df) == 0:
            raise RuntimeError("No observations available. Initialize first.")
        
        # Convert data to torch tensors
        X = torch.from_numpy(self.observed_df[self.feature_columns].to_numpy(dtype=np.float64)).double().to(self.device)

        y = torch.from_numpy(self.observed_df[self.target_column].to_numpy(dtype=np.float64)).double().to(self.device).unsqueeze(-1) 
        
        # Normalize targets
        y_mean = y.mean()
        y_std = y.std()
        if y_std > 0:
            y_normalized = (y - y_mean) / y_std
        else:
            y_normalized = y - y_mean
        
        self.y_mean = y_mean.item()
        self.y_std = y_std.item() if y_std > 0 else 1.0
        
        # Use standard GP with automatic relevance determination (ARD)
        # ARD kernel automatically handles high dimensions
        self.model = SingleTaskGP(
            train_X=X,
            train_Y=y_normalized,
            covar_module=None  # Uses default Matern kernel with ARD
        )
        
        # Fit with MLE (much faster than MCMC)
        mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
        fit_gpytorch_mll(mll)
        
    def fit_saasbo(self, warmup_steps: int = 256, num_samples: int = 256, 
                   thinning: int = 16, use_warm_start: bool = True) -> None:
        '''
        Fit the SAASBO model to observed data.
        
        Parameters:
        - warmup_steps: Number of MCMC warmup steps
        - num_samples: Number of MCMC samples to draw
        - thinning: Thinning factor for MCMC samples
        - use_warm_start: If True and model exists, use previous samples as warm start
        '''
        if len(self.observed_df) == 0:
            raise RuntimeError('No observations available. Initialize first.')
        
        # print(self.observed_df[self.feature_columns].values.dtype, self.observed_df[self.feature_columns].values.shape)
        # print(self.observed_df[self.feature_columns].values[0])
        # Convert data to torch tensors
        # X = torch.tensor(
        #     np.stack(self.observed_df[self.feature_columns].values), 
        #     dtype=torch.double, 
        #     device=self.device
        # )
        X = torch.from_numpy(self.observed_df[self.feature_columns].to_numpy(dtype=np.float64)).double().to(self.device)
        # y = torch.tensor(
        #     np.stack(self.observed_df[self.target_column].values), 
        #     dtype=torch.double, 
        #     device=self.device
        # ).unsqueeze(-1)
        y = torch.from_numpy(self.observed_df[self.target_column].to_numpy(dtype=np.float64)).double().to(self.device).unsqueeze(-1) 
        # Normalize targets
        y_mean = y.mean()
        y_std = y.std()
        if y_std > 0:
            y_normalized = (y - y_mean) / y_std
        else:
            y_normalized = y - y_mean
        
        # Store normalization parameters
        self.y_mean = y_mean.item()
        self.y_std = y_std.item() if y_std > 0 else 1.0
        
        # Check if we can use warm start (fewer samples needed after first fit)
        if use_warm_start and self.model is not None:
            # For subsequent fits, use fewer samples since we're making incremental updates
            warmup_steps = max(128, warmup_steps // 2)
            num_samples = max(128, num_samples // 2)
        
        # Initialize SAASBO model with new data
        self.model = SaasFullyBayesianSingleTaskGP(
            train_X=X,
            train_Y=y_normalized,
        )
        
        # Fit the model using NUTS sampler
        fit_fully_bayesian_model_nuts(
            self.model,
            warmup_steps=warmup_steps,
            num_samples=num_samples,
            thinning=thinning,
            disable_progbar=True
        )
    
    def acquisition(self, X: np.ndarray) -> np.ndarray:
        '''Compute acquisition function values using SAASBO posterior.'''
        if self.model is None:
            raise RuntimeError('Model not fitted. Call fit_saasbo first.')
        
        X_tensor = torch.tensor(X, dtype=torch.double, device=self.device)
        
        if self.acquisition_func == 'ei':
            # Expected Improvement
            y_best = self.observed_df[self.target_column].max()
            y_best_normalized = (y_best - self.y_mean) / self.y_std
            
            acq_func = ExpectedImprovement(
                model=self.model,
                best_f=y_best_normalized,
                maximize=True
            )
            
            with torch.no_grad():
                acq_values = acq_func(X_tensor.unsqueeze(-2))
            
            return acq_values.cpu().numpy().flatten()
            
        elif self.acquisition_func == 'ucb':
            # Upper Confidence Bound
            acq_func = UpperConfidenceBound(
                model=self.model,
                beta=self.beta
            )
            
            with torch.no_grad():
                acq_values = acq_func(X_tensor.unsqueeze(-2))
            
            return acq_values.cpu().numpy().flatten()
        else:
            raise ValueError(f'Unknown acquisition function: {self.acquisition_func}')
    
    def get_posterior_stats(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        '''Get mean and standard deviation from SAASBO posterior.'''
        if self.model is None:
            raise RuntimeError('Model not fitted. Call fit_saasbo first.')
        
        X_tensor = torch.tensor(X, dtype=torch.double, device=self.device)
        
        with torch.no_grad():
            posterior = self.model.posterior(X_tensor)
            mean = posterior.mean.cpu().numpy().flatten()
            variance = posterior.variance.cpu().numpy().flatten()
            std = np.sqrt(variance)
        
        # Denormalize
        mean = mean * self.y_std + self.y_mean
        std = std * self.y_std
        
        return mean, std
    
    def train_rf(self, X, Y):
        ''' Train the RF model to be used as the true objective function in prediction. '''

        self.rf.fit(X, Y)
    
    def update_rf(self):
        ''' Update the Random Forest model that will be used to predict activity.'''
        self.rf.fit(
            self.training_data[self.feature_columns].values.reshape(len(self.training_data[self.feature_columns].values), -1), 
            pd.to_numeric(self.training_data[self.true_column], errors='coerce').astype(int).to_numpy()
        )

    def eval_function(self, X, uncertainty):
        '''Define the base eval function balancing activity and uncertainty.'''
        alpha = 1.0
        beta = -0.1
        
        return alpha * (self.rf.predict_proba(X[self.feature_columns].values.reshape(1, -1))[0][1]) + beta * uncertainty

    def eval_function_w_diversity(self, X, uncertainty):
        '''Define evaluation function balancing activity, uncertainty, and diversity.'''
        alpha = 0.7
        beta = -0.1
        delta = 0.4

        return float(min(
            alpha * (self.rf.predict_proba(X[self.feature_columns].values.reshape(1, -1))[0][1]) + 
            beta * uncertainty + 
            delta * self.calculate_diversity(X), 
            1
        ))

    def calculate_diversity(self, X):
        '''Calculate the diversity of a point relative to observed points.'''
        dissimilarity = self.tanimoto_dissimilarity(
            X[self.feature_columns].values, 
            self.observed_df[self.feature_columns].values
        ).reshape(1, self.observed_df.shape[0])
        
        return np.average(dissimilarity)
    
    def update_similarities(self):
        '''Update the similarities column of the observed points.'''
        dissimilarity = self.tanimoto_dissimilarity(
            self.observed_df[self.feature_columns].values, 
            self.observed_df[self.feature_columns].values
        ).reshape(self.observed_df.shape[0], self.observed_df.shape[0])
        row_dissimilarity = [np.average(row) for row in dissimilarity]

        self.observed_df[self.diversity_column] = row_dissimilarity

    def update_iteration_similarities(self):
        '''Update the similarities column for iteration observations.'''
        dissimilarity = self.tanimoto_dissimilarity(
            self.iteration_observed_df[self.feature_columns].values, 
            self.iteration_observed_df[self.feature_columns].values
        ).reshape(self.iteration_observed_df.shape[0], self.iteration_observed_df.shape[0])
        row_dissimilarity = [np.average(row) for row in dissimilarity]

        self.iteration_observed_df[self.diversity_column] = row_dissimilarity

    def tanimoto_dissimilarity(self, X, Y, X_batch_size=50, Y_batch_size=50):
        '''Computes tanimoto dissimilarity between two vectors.'''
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
            X_batch = X[X_start_idx:X_end_idx, :]
            for Y_batch_i in range(Y_total_batches):
                Y_start_idx = Y_batch_i * Y_batch_size
                Y_end_idx = min((Y_batch_i + 1) * Y_batch_size, Y.shape[0])
                Y_batch = Y[Y_start_idx:Y_end_idx, :]
                
                numerator = np.dot(X_batch, Y_batch.T).flatten()
                denominator = n_features - np.dot(1 - X_batch, (1 - Y_batch).T).flatten()
                
                tan_sim.append(numerator / denominator)
        tan_sim = np.hstack(tan_sim)
        return 1.0 - tan_sim
            

    def suggest_next_point(self, force_refit: bool = False, fast_run: bool = True) -> Tuple[pd.Series, float]:
        '''
        Suggest next point to evaluate and its uncertainty.
        
        Parameters:
        - force_refit: Force refitting even if refit_interval hasn't been reached
        '''
        # Check if we need to refit the model
        should_refit = (
            self.model is None or 
            force_refit or 
            self.iterations_since_fit >= self.refit_interval
        )
        
        if should_refit:
            self.fit_fast_gp()
            self.iterations_since_fit = 0
        
        candidate_X = self.candidate_df[self.feature_columns].values
        means, stds = self.get_posterior_stats(candidate_X)
        acq_values = self.acquisition(candidate_X)
        
        # Exclude already observed points
        observed_X = self.observed_df[self.feature_columns].values
        is_new = ~np.any(np.all(candidate_X[:, None] == observed_X, axis=-1), axis=1)
        valid_indices = np.where(is_new)[0]
        
        if len(valid_indices) == 0:
            raise RuntimeError('No unobserved candidates remaining')
            
        best_idx = valid_indices[np.argmax(acq_values[valid_indices])]
        next_point = self.candidate_df.iloc[best_idx]
        ## Converting the values from the next point to numeric types that are not np.object related
        #next_point[self.feature_columns] = next_point[self.feature_columns].apply(pd.to_numeric)
        uncertainty = stds[best_idx]
        
        self.iterations_since_fit += 1
        
        return next_point, uncertainty
    
    def standardize_feature_values(self, point):
        ''' Standardize the "next_point" so that the values are of normal types not np.objects types'''
    
    def add_observation(self, new_point: pd.Series) -> None:
        '''Add a new observation to the dataset.'''
        if not all(col in new_point.index for col in self.candidate_df.columns):
            raise ValueError('New point must contain all columns from candidate data')
        self.observed_df = pd.concat([self.observed_df, new_point.to_frame().T], ignore_index=True)

    def add_iteration_observation(self, new_point: pd.Series) -> None:
        '''Add a new observation to the iteration dataset.'''
        if not all(col in new_point.index for col in self.candidate_df.columns):
            raise ValueError('New point must contain all columns from candidate data')
        self.iteration_observed_df = pd.concat([self.iteration_observed_df, new_point.to_frame().T], ignore_index=True)

    def get_indices_of_update(self, update_frame):
        '''Gets the indices of the values in the observed dataframe for updates.'''
        matching_indices = update_frame[self.mol_index_column].values

        ix = np.array(matching_indices, dtype=int)
        ix = ix[(ix >= 0) & (ix < len(self.iteration_observed_df))]
        self.iteration_observed_df = self.iteration_observed_df.drop(self.iteration_observed_df.index[ix])

        non_matching_indices = self.observed_df.index[
            self.observed_df[self.smiles_column].eq(self.iteration_observed_df[self.smiles_column])
        ]

        return matching_indices, non_matching_indices

    def update_true_values(self, update_frame):
        '''Updates the Bayesian Optimizer after every run to learn from the true values.'''
        new_values = self.get_true_values(update_frame)
        indices, non_matching_indices = self.get_indices_of_update(update_frame)

        self.observed_df.loc[indices, self.target_column] = new_values
        self.training_data = pd.concat([self.training_data, self.observed_df.loc[indices]]).reset_index(drop=True)

        self.observed_df.drop(non_matching_indices, axis='index', inplace=True)
        self.observed_df.reset_index(drop=True)

        self.fit_saasbo()

    def get_true_values(self, update_frame):
        '''Get the true values of the chosen dataframe for the update.'''
        true_values = update_frame[self.true_column].tolist()
        return true_values
    
    def optimize(self, 
                 n_iter: int = 10,
                 initial_samples: Optional[int] = 5) -> Tuple[pd.DataFrame, List[float]]:
        '''
        Run optimization process.
        
        Parameters:
        - n_iter: Number of optimization iterations
        - initial_samples: Number of random samples for initialization
        
        Returns:
        - Tuple of (all observations, list of uncertainties at each step)
        '''
        self.iteration_observed_df = pd.DataFrame(columns=self.candidate_df.columns)

        if initial_samples is not None:
            self.initialize_random(initial_samples)
            # Evaluate initial samples
            for _, row in self.observed_df.iterrows():
                rf_prediction = self.rf.predict_proba(row[self.feature_columns].values.reshape(1, -1))[0][1]
                self.observed_df.at[row.name, self.target_column] = rf_prediction
            
            self.observed_df.reset_index(drop=True, inplace=True)

        for i in range(n_iter):
            try:
                # print('Value and Type: %s/%s'%(self.observed_df[self.feature_columns].values, type(self.observed_df[self.feature_columns].values)))
                ## The next_row that is added onto the dataframes is the problem -- each value within it is of value np.int64 rather than int
                next_point, uncertainty = self.suggest_next_point()
                y_next = self.eval_function_w_diversity(next_point, uncertainty)
                # print('Value and Type: %s/%s'%(next_point[self.feature_columns].values, type(next_point[self.feature_columns].values)))

                new_row = next_point.copy()
                new_row[self.target_column] = y_next
                new_row[self.mol_index_column] = self.observed_df.index[-1] + 1 
                
                self.add_observation(new_row)
                self.add_iteration_observation(new_row)
                self.uncertainties.append(uncertainty)

                print(f'Selected Point {i+1}:')
                print(f'Target value: {y_next:.3f}')
                print(f'Uncertainty: {uncertainty:.3f}\n')
                
            except RuntimeError as e:
                print(f'Stopping early: {str(e)}')
                break
        
        self.update_iteration_similarities()
        self.observed_df.reset_index(inplace=True, drop=True)
        
        return self.iteration_observed_df, self.uncertainties