import numpy as np
import pandas as pd
import torch
from botorch.models import SingleTaskGP
from botorch.fit import fit_gpytorch_mll
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch.acquisition import UpperConfidenceBound, ExpectedImprovement
from sklearn.ensemble import RandomForestClassifier
from typing import Optional, Tuple, List
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from joblib import dump, load
from collections import Counter
import time


class FastBayesianOptimizer:
    def __init__(self, 
                 candidate_df: pd.DataFrame,
                 feature_columns: List[str],
                 target_column: str,
                 true_column: str,
                 training_data: pd.DataFrame, 
                 initialization_data: pd.DataFrame, 
                 smiles_column: str = 'SMILES', 
                 diversity_column: str = 'Diversity',
                 acquisition_func: str = 'ucb',
                 fingerprint_length: int = 1024,
                 xi: float = 0.01,
                 beta: float = 2.0,
                 device: str = 'cpu',
                 refit_interval: int = 1,
                 random_state: Optional[int] = None):

        self.candidate_df = candidate_df
        self.feature_columns = feature_columns
        self.target_column = target_column
        self.smiles_column = smiles_column
        self.true_column = true_column
        self.diversity_column = diversity_column
        self.fingerprint_length = fingerprint_length
        self.mol_index_column = 'Observed_Index'

        self.training_data = training_data
        self.initialization_data = initialization_data
        
        self.acquisition_func = acquisition_func
        self.xi = xi
        self.beta = beta
        self.device = torch.device(device)
        print('Device: %s'%(self.device))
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
        self.pending_suggestions = pd.DataFrame(columns=candidate_df.columns)

        self.timers = {}
        self.timers['Fitting Time'] = []
        self.timers['Batch Suggestion Time'] = []
        self.timers['Update Model Time'] = []

        self.uncertainties = []
        self.model = None
        
        # Set random seeds
        if random_state is not None:
            torch.manual_seed(random_state)
            np.random.seed(random_state)
    
    def fit_gp(self) -> None:
        """
        Fit standard GP using MLE 
        """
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
        
        # Create standard GP model
        self.model = SingleTaskGP(
            train_X=X,
            train_Y=y_normalized,
            covar_module=None
        )
        
        # Fit using MLE (fast!)
        mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
        fit_gpytorch_mll(mll)
        
        print(f"GP fitted with {len(X)} observations")
    
    def get_posterior_stats(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Get mean and std from GP posterior."""
        if self.model is None:
            raise RuntimeError("Model not fitted. Call fit_gp first.")
        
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
    
    def acquisition(self, X: np.ndarray) -> np.ndarray:
        """Compute acquisition function values."""
        if self.model is None:
            raise RuntimeError("Model not fitted.")
        
        X_tensor = torch.tensor(X, dtype=torch.double, device=self.device)
        
        if self.acquisition_func == 'ei':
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
            acq_func = UpperConfidenceBound(
                model=self.model,
                beta=self.beta
            )
            
            with torch.no_grad():
                acq_values = acq_func(X_tensor.unsqueeze(-2))
            
            return acq_values.cpu().numpy().flatten()
        else:
            raise ValueError(f"Unknown acquisition function: {self.acquisition_func}")
    
    def initialize_random(self, n_samples: int = 5) -> None:
        """Initialize with random samples."""
        if n_samples <= 0:
            raise ValueError("n_samples must be positive")
        if n_samples > len(self.candidate_df):
            raise ValueError("n_samples cannot exceed available candidates")
            
        initial_samples = self.candidate_df.sample(n_samples, random_state=self.rng)
        self.observed_df = initial_samples.copy()

    def initialize_with_data(self) -> None:
        ''' Initialize the Optimizer with Data'''

        self.observed_df = self.initialization_data.copy()
    
    def update_rf(self):
        """Update the Random Forest model."""
        self.rf.fit(
            self.training_data[self.feature_columns].values.reshape(
                len(self.training_data[self.feature_columns].values), -1
            ), 
            pd.to_numeric(self.training_data[self.true_column], errors='coerce').astype(int).to_numpy()
        )
    
    def eval_function_w_diversity(self, X, uncertainty):
        """Evaluation function balancing activity, uncertainty, and diversity."""
        alpha = 0.7
        beta = -0.1
        delta = 0.4

        if(len(X) > 1):
            activity_values = []
            for i in range(len(X)):
                row_uncertainty = uncertainty[i]
                activity_values.append(min(alpha * (self.rf.predict_proba(X[i].reshape(1, -1))[0][1]) + (beta * row_uncertainty) + (delta * self.calculate_diversity_for_acq(X[i])), 1))

            return activity_values
        
        else:
            return min(
                alpha * (self.rf.predict_proba(X[self.feature_columns].values.reshape(1, -1))[0][1]) + 
                beta * uncertainty + 
                delta * self.calculate_diversity(X), 
                1
            )
    
    def scoring_function(self, pd_row):
        ''' Calculate the eval function value for the BO to optimize over'''
        alpha = 0.85
        beta = -0.1
        delta = 0.4

        return float(min(
            alpha * (pd_row['Predicted_Activity']) + 
            beta * (pd_row['Uncertainty']) + 
            delta * (pd_row[self.diversity_column]), 
            1
        ))

    
    def calculate_diversity(self, X):
        """Calculate diversity of point relative to observed points."""
        if len(self.observed_df) == 0:
            return 0.0
        dissimilarity = self.tanimoto_dissimilarity(
            X[self.feature_columns].values, 
            self.observed_df[self.feature_columns].values
        ).reshape(1, self.observed_df.shape[0])
        
        return np.average(dissimilarity)
    
    def calculate_diversity_for_acq(self, X):
        """Calculate diversity of point relative to observed points."""
        if len(self.observed_df) == 0:
            return 0.0
        dissimilarity = self.tanimoto_dissimilarity(
            X, 
            self.observed_df[self.feature_columns].values
        ).reshape(1, self.observed_df.shape[0])
        
        return np.average(dissimilarity)

    def calculate_diversity_to_set(self, point, point_set):
        """Calculate average diversity from point to set of points."""
        if len(point_set) == 0:
            return 0.0
        dissimilarity = self.tanimoto_dissimilarity(point, point_set)
        return np.mean(dissimilarity)
    
    def tanimoto_dissimilarity(self, X, Y, X_batch_size=50, Y_batch_size=50):
        """Compute tanimoto dissimilarity between two vectors."""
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
                
                # adapted from: https://github.com/deepchem/deepchem/blob/2531eca8564c1dc68910d791b0bcd91fd586afb9/deepchem/trans/transformers.py#L752
                numerator = np.dot(X_batch, Y_batch.T).flatten()
                denominator = n_features - np.dot(1 - X_batch, (1 - Y_batch).T).flatten()
                
                tan_sim.append(numerator / denominator)
        tan_sim = np.hstack(tan_sim)
        return 1.0 - tan_sim
    
    def train_rf(self, X, Y):
        ''' Train the RF model to be used as the true objective function in prediction. '''

        self.rf.fit(X, Y)
    
    
    def initialize_optimizer(self, initial_samples: int = 100):
        ''' Initialize the Optimizer '''

        if(len(self.initialization_data) != 0):
            self.initialize_with_data()
        else:
            self.initialize_random(initial_samples)
        
        for idx, row in self.observed_df.iterrows():
            
            try:
                pred = self.rf.predict_proba(row[self.feature_columns].values.reshape(1, -1))[0][1]
            except:
                print('Random Forest did not see a postive value. The predictions may be inaccurate. ')
                pred = self.rf.predict_proba(row[self.feature_columns].values.reshape(1, -1))[0][0]

            self.observed_df.at[idx, self.target_column] = pred
    
    def suggest_batch(self, n_suggestions: int = 500, 
                     diversity_weight: float = 0.3) -> pd.DataFrame:
        """
        Suggest a batch of molecules efficiently.
        """
        print(f"\n=== Suggesting batch of {n_suggestions} molecules ===")
        print("Fitting the Optimizer.")
        
        start_fit = time.time()
        
        # Fit GP once
        self.fit_gp()
        
        fit_time = time.time() - start_fit
        self.timers['Fitting Time'].append(fit_time)
        print(f"Finished fitting the Optimizer.")
        print(f"Fitting Time: {fit_time:.2f}s")
        
        # Get predictions for all candidates
        candidate_X = self.candidate_df[self.feature_columns].values
        means, stds = self.get_posterior_stats(candidate_X)
        
        # Exclude already observed points
        observed_X = self.observed_df[self.feature_columns].values
        is_new = ~np.any(np.all(candidate_X[:, None] == observed_X, axis=-1), axis=1)
        valid_indices = np.where(is_new)[0]
        
        if len(valid_indices) < n_suggestions:
            print(f"Warning: Only {len(valid_indices)} unobserved candidates remaining")
            n_suggestions = len(valid_indices)
        
        #candidate_X[valid_indices][self.target_column] = self.eval_function_w_diversity(candidate_X[valid_indices], stds[valid_indices])
        
        # Compute acquisition values
        acq_values = self.acquisition(candidate_X[valid_indices])

        ## Chagne the initial randomization with using the FDA training data
        
        # Greedy batch selection with diversity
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
        
        # Get selected molecules
        final_indices = valid_indices[selected_indices]
        suggestions = self.candidate_df.iloc[final_indices].copy()
        
        # CRITICAL: Use RF for activity prediction, not GP!
        rf_predictions = np.array([
            self.rf.predict_proba(candidate_X[idx].reshape(1, -1))[0][1]
            for idx in final_indices
        ])
        
        # Calculate diversity for each suggestion
        diversities = np.array([
            self.calculate_diversity_to_set(
                candidate_X[idx].reshape(1, -1),
                self.observed_df[self.feature_columns].values
            ) if len(self.observed_df) > 0 else 0.0
            for idx in final_indices
        ])
        
        # Add comprehensive prediction info
        suggestions['Predicted_Activity'] = rf_predictions
        suggestions['Utility_Score'] = means[final_indices]
        suggestions['Uncertainty'] = stds[final_indices]
        suggestions[self.diversity_column] = diversities
        suggestions['Acquisition_Score'] = acq_values[selected_indices]
        
        for _, row in suggestions.iterrows():
            suggestions.at[row.name, self.target_column] = self.scoring_function(row)
        
        self.pending_suggestions = suggestions.copy()
        
        print(f"Selected {len(suggestions)} molecules")
        print(f"Mean predicted activity (RF): {rf_predictions.mean():.3f}")
        print(f"Max predicted activity (RF): {rf_predictions.max():.3f}")
        print(f"Mean utility score (GP): {means[final_indices].mean():.3f}")
        print(f"Mean GP uncertainty: {stds[final_indices].mean():.3f}")
        print(f"Mean diversity: {diversities.mean():.3f}")
        
        self.timers['Batch Suggestion Time'].append(time.time() - start_fit)

        return suggestions
    
    def update_with_selected_subset(self, selected_molecules: pd.DataFrame) -> None:
        """Update BO with the subset that was actually evaluated."""
        if self.true_column not in selected_molecules.columns:
            raise ValueError(f"selected_molecules must contain {self.true_column}")
        
        update_start_time = time.time()
        print(f"\n=== Updating with {len(selected_molecules)} confirmed observations ===")
        
        for idx, row in selected_molecules.iterrows():
            new_row = row.copy()
            new_row[self.target_column] = row[self.true_column]
            
            if len(self.observed_df) == 0:
                new_row[self.mol_index_column] = 0
            else:
                new_row[self.mol_index_column] = self.observed_df.index[-1] + 1
            
            self.observed_df = pd.concat(
                [self.observed_df, new_row.to_frame().T], 
                ignore_index=True
            )
        
        self.training_data = pd.concat(
            [self.training_data, selected_molecules], 
            ignore_index=True
        )
        
        self.pending_suggestions = pd.DataFrame(columns=self.candidate_df.columns)
        
        print(f"Total observations now: {len(self.observed_df)}")
        
        self.update_rf()

        self.timers['Update Model Time'].append(time.time() - update_start_time)
    
    def get_timer(self):
        ''' Returns the timers calculated from the model '''
        return self.timers
    
    def save_model(self, filepath, compress: int = 3) -> None:
        """Save the optimizer state."""
        state = {
            'candidate_df': self.candidate_df,
            'feature_columns': self.feature_columns,
            'target_column': self.target_column,
            'initialization_data' : self.initialization_data,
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
            'timers' : self.timers,
            'observed_df': self.observed_df,
            'uncertainties': self.uncertainties,
            'model_state': self.model.state_dict() if self.model is not None else None,
        }
        dump(state, filepath, compress=compress)

    @classmethod
    def load_model(cls, filepath) -> 'FastBayesianOptimizer':
        '''Load an optimizer from a saved file.'''
        state = load(filepath)
        
        optimizer = cls(
            candidate_df=state['candidate_df'],
            feature_columns=state['feature_columns'],
            target_column=state['target_column'],
            smiles_column=state['smiles_column'],
            true_column=state['true_column'],
            training_data=state['training_data'],
            initialization_data = state['initialization_data'],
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
        optimizer.timers = state['timers']
        
        # Restore model state if it exists
        if state['model_state'] is not None and len(optimizer.observed_df) > 0:
            optimizer.fit_gp()
            optimizer.model.load_state_dict(state['model_state'])
        
        optimizer.rng = np.random.RandomState(state['random_state'])
        
        return optimizer
