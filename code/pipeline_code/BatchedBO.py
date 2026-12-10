import numpy as np
import pandas as pd
import torch
from botorch.models import SingleTaskGP
from botorch.fit import fit_gpytorch_mll
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch.acquisition import UpperConfidenceBound, ExpectedImprovement
import torch.nn as nn
# import torch.nn.functional as F
import random
from sklearn.ensemble import RandomForestClassifier
from chemprop_wrapper import ChempropObject
from typing import Optional, Tuple, List
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from joblib import dump, load
import time
import gc
from TanimotoKernel import TanimotoKernel
from gpytorch.kernels import ScaleKernel
import psutil
import sys


class BatchedBayesianOptimizer:
    '''
    Memory-optimized version of FastBayesianOptimizer.

    '''
    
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
                 pruning : bool = False,
                 pruning_amount : int = 10000,
                 oversampling_method : str = 'bayesian',
                 oversampling_amount : int = 250,
                 xi: float = 0.01,
                 beta: float = 2.0,
                 device: str = 'cpu',
                 refit_interval: int = 1,
                 random_state: Optional[int] = None,
                 chunk_size: int = 1000,
                 comparison_chunk_size: int = 5000,
                 activity_predictor: str = 'forest', 
                 lp_gamma : float = 4.0): 
        
        # Use reference instead of copy to save memory
        self.candidate_df = candidate_df 
        self.feature_columns = feature_columns
        self.target_column = target_column
        self.smiles_column = smiles_column
        self.true_column = true_column
        self.diversity_column = diversity_column
        self.fingerprint_length = fingerprint_length
        self.mol_index_column = 'Observed_Index'
        self.chunk_size = chunk_size 
        self.comparison_chunk_size = comparison_chunk_size
        
        self.training_data = training_data
        self.initialization_data = initialization_data
        ## Add the next 3 into init values
        self.filtering = 'rf'
        self.pruning = pruning
        self.pruning_to_keep = pruning_amount
        
        self.acquisition_func = acquisition_func
        self.xi = xi
        self.beta = beta
        self.device = torch.device(device)
        print(f'Device: {self.device}')
        self.refit_interval = refit_interval
        self.iterations_since_fit = 0
        self.random_state = random_state
        self.rng = np.random.RandomState(random_state)
        self.activity_predictor = activity_predictor

        self.lp_gamma = lp_gamma

        ### FROM AID_902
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

        if(self.activity_predictor == 'forest'):
            #self.rf = RandomForestClassifier(n_estimators=8000, max_features='log2', min_samples_leaf=1, class_weight='balanced', n_jobs=-1)
            self.rf = RandomForestClassifier(**self.rf_params)
            self.chemprop_model = None

        elif(self.activity_predictor == 'chemprop'):
            self.chemprop_model = ChempropObject(smiles_column=smiles_column,
                                    target_column=true_column,
                                    random_seed=random_state)
            self.rf = None

        self.fpgen = AllChem.GetRDKitFPGenerator(fpSize=fingerprint_length)
        self.intitalize_nn()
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

        self.oversampling_amount = oversampling_amount
        self.oversampling_method = oversampling_method #'bayesian' or 'random'
        
        # Set random seeds
        if random_state is not None:
            torch.manual_seed(random_state)
            np.random.seed(random_state)
    
    def fit_gp(self) -> None:
        '''
        Fit standard GP using MLE.
        '''
        if len(self.observed_df) == 0:
            raise RuntimeError("No observations available. Initialize first.")
        
        # Convert data to torch tensors
        X = torch.from_numpy(self.observed_df[self.feature_columns].to_numpy(dtype=np.float32)).double().to(self.device)

        y = torch.from_numpy(self.observed_df[self.target_column].to_numpy(dtype=np.float32)).double().to(self.device).unsqueeze(-1) 
        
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
            covar_module=ScaleKernel(TanimotoKernel())
        )
        # Fit using MLE
        mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
        fit_gpytorch_mll(mll)
        
        print(f"GP fitted with {len(X)} observations")

    def _find_unobserved_chunked(self, candidate_X: np.ndarray) -> np.ndarray:
        '''
        Memory-efficient check for which candidates haven't been observed.
        
        Instead of creating a (n_candidates, n_observed, n_features) array,
        processes in chunks to keep peak memory at (chunk_size, n_observed, n_features).
        
        Returns:
            Boolean array of shape (n_candidates,) - True if candidate is new
        '''
        if len(self.observed_df) == 0:
            return np.ones(len(candidate_X), dtype=bool)
        
        observed_X = self.observed_df[self.feature_columns].values
        n_candidates = len(candidate_X)
        is_new = np.ones(n_candidates, dtype=bool)
        
        # Process in chunks to avoid memory explosion
        for start in range(0, n_candidates, self.comparison_chunk_size):
            end = min(start + self.comparison_chunk_size, n_candidates)
            chunk = candidate_X[start:end]
            
            # This creates array of shape (chunk_size, n_observed, n_features)
            # Instead of (n_candidates, n_observed, n_features)
            matches = np.all(chunk[:, None, :] == observed_X[None, :, :], axis=2)
            is_new[start:end] = ~np.any(matches, axis=1)
            
            # Progress indicator for large datasets
            if n_candidates > 50000 and start > 0 and (start // self.comparison_chunk_size) % 20 == 0:
                print(f"    Deduplication progress: {end}/{n_candidates}")
        
        return is_new
    
    def _find_unobserved_hash(self, candidate_X: np.ndarray) -> np.ndarray:
        if len(self.observed_df) == 0:
            return np.ones(len(candidate_X), dtype=bool)
        
        # Force consistent dtype
        observed_X = self.observed_df[self.feature_columns].values.astype(candidate_X.dtype)
        observed_hashes = {row.tobytes() for row in observed_X}
        
        is_new = np.array([
            row.tobytes() not in observed_hashes 
            for row in candidate_X
        ])
        return is_new
    
    def get_posterior_stats_chunked(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        '''
        Get mean and std from GP posterior in chunks to avoid memory explosion.
        
        This is the critical memory optimization for large candidate sets.
        '''
        if self.model is None:
            raise RuntimeError("Model not fitted. Call fit_gp first.")
        
        n_samples = len(X)
        means = np.zeros(n_samples, dtype=np.float64)
        stds = np.zeros(n_samples, dtype=np.float64)
        
        print(f"Processing {n_samples} candidates in chunks of {self.chunk_size}...")
        
        # Process in chunks
        for i in range(0, n_samples, self.chunk_size):
            end_idx = min(i + self.chunk_size, n_samples)
            X_chunk = torch.tensor(X[i:end_idx], dtype=torch.double, device=self.device)
            
            with torch.no_grad():
                posterior = self.model.posterior(X_chunk)
                means[i:end_idx] = posterior.mean.cpu().numpy().flatten()
                variance = posterior.variance.cpu().numpy().flatten()
                stds[i:end_idx] = np.sqrt(variance)
            
            # Clear GPU memory if using CUDA
            if self.device.type == 'cuda':
                torch.cuda.empty_cache()
            
            # Progress indicator
            if (i // self.chunk_size) % 10 == 0:
                print(f"  Processed {end_idx}/{n_samples} candidates...")
        
        # Denormalize
        means = means * self.y_std + self.y_mean
        stds = stds * self.y_std
        
        return means, stds
    
    def get_posterior_stats(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        '''
        Now calls chunked version by default.
        '''
        return self.get_posterior_stats_chunked(X)
    
    def acquisition_chunked(self, X: np.ndarray) -> np.ndarray:
        '''
        Compute acquisition function values in chunks.
        '''
        if self.model is None:
            raise RuntimeError("Model not fitted.")
        
        n_samples = len(X)
        acq_values = np.zeros(n_samples, dtype=np.float64)
        
        for i in range(0, n_samples, self.chunk_size):
            end_idx = min(i + self.chunk_size, n_samples)
            X_chunk = torch.tensor(X[i:end_idx], dtype=torch.double, device=self.device)
            
            if self.acquisition_func == 'ei':
                y_best = self.observed_df[self.target_column].max()
                y_best_normalized = (y_best - self.y_mean) / self.y_std
                
                acq_func = ExpectedImprovement(
                    model=self.model,
                    best_f=y_best_normalized,
                    maximize=True
                )
                
                with torch.no_grad():
                    acq_values[i:end_idx] = acq_func(X_chunk.unsqueeze(-2)).cpu().numpy().flatten()
                
            elif self.acquisition_func == 'ucb':
                acq_func = UpperConfidenceBound(
                    model=self.model,
                    beta=self.beta
                )
                
                with torch.no_grad():
                    acq_values[i:end_idx] = acq_func(X_chunk.unsqueeze(-2)).cpu().numpy().flatten()
            
            # Clear GPU memory if using CUDA
            if self.device.type == 'cuda':
                torch.cuda.empty_cache()
        
        return acq_values
    
    def acquisition(self, X: np.ndarray) -> np.ndarray:
        '''
        Calls chunked version by default.
        '''
        return self.acquisition_chunked(X)
    
    def initialize_random(self, n_samples: int = 5) -> None:
        '''Initialize with random samples.'''
        if n_samples <= 0:
            raise ValueError("n_samples must be positive")
        if n_samples > len(self.candidate_df):
            raise ValueError("n_samples cannot exceed available candidates")
        
        initial_samples = self.candidate_df.sample(n_samples, random_state=self.rng)
        self.observed_df = initial_samples.copy()
    
    def initialize_with_data(self) -> None:
        '''Initialize the Optimizer with Data.'''
        self.observed_df = self.initialization_data.copy()

    def predict_probability(self, data, use_dataframe = None, use_row = None):
        '''Runs the predict probability based on activity predictor'''
        if(use_row != None):
            if(self.activity_predictor == 'forest'):
                try:
                    return self.rf.predict_proba(data[self.feature_columns].values.reshape(1, -1))[0][1]
                except:
                    print('Random Forest did not see a postive value. The predictions may be inaccurate. ')
                    return self.rf.predict_proba(data[self.feature_columns].values.reshape(1, -1))[0][0]

            elif(self.activity_predictor == 'chemprop'):

                return self.chemprop_model.predict_row(data)
            
        elif(use_dataframe != None):

            if(self.activity_predictor == 'forest'):
                no_positives = False
                try:
                    rf_predictions = self.rf.predict_proba(data)[:, 1]
                except:
                    no_positives = True
                    rf_predictions = self.rf.predict_proba(data)[:, 0]
                if(no_positives):
                    print('Random Forest has no positive training samples. ')

                return rf_predictions
            elif(self.activity_predictor == 'chemprop'):

                return self.chemprop_model.predict(dataset=data)


    def initialize_optimizer(self, initial_samples: int = 100):
        ''' Initialize the Optimizer '''

        if(len(self.initialization_data) != 0):
            self.initialize_with_data()
        else:
            self.initialize_random(initial_samples)

        if(self.activity_predictor == 'chemprop'):
            preds = self.predict_probability(data=self.observed_df, use_dataframe=True)
        elif(self.activity_predictor == 'forest'):
            preds = self.predict_probability(data=self.observed_df[self.feature_columns].values.astype(np.float32), use_dataframe=True)

        self.observed_df[self.target_column] = np.array(preds)
        
        # for idx, row in self.observed_df.iterrows():

        #     pred = self.predict_probability(data=row, use_row=True)
        #     self.observed_df.at[idx, self.target_column] = pred
            # try:
            #     pred = self.rf.predict_proba(row[self.feature_columns].values.reshape(1, -1))[0][1]
            # except:
            #     print('Random Forest did not see a postive value. The predictions may be inaccurate. ')
            #     pred = self.rf.predict_proba(row[self.feature_columns].values.reshape(1, -1))[0][0]
            ## Predicts probability based on different activity predictors


    def train_rf(self, X, Y):
        ''' Train the RF model to be used as the true objective function in prediction. '''

        self.rf.fit(X, Y)

    def train_chemprop(self, train_set):
        ''' Train the Chemprop model to be used in scoring '''
        self.chemprop_model.train_model(train_set)
    
    def update_predictors(self):
        '''Update the activity predictors'''
        if(self.activity_predictor == 'forest'):
            self.update_rf()

        elif(self.activity_predictor == 'chemprop'):
            self.chemprop_model.train_model(self.training_data)

    def update_rf(self):
        '''Update the Random Forest model.'''
        print(f"Updating RF with {len(self.training_data)} training samples...")
        
        X_train = self.training_data[self.feature_columns].values.reshape(
            len(self.training_data[self.feature_columns].values), -1
        )
        y_train = pd.to_numeric(
            self.training_data[self.true_column], errors='coerce'
        ).astype(int).to_numpy()
        
        self.rf.fit(X_train, y_train)
        print("RF updated successfully")
    
    def tanimoto_dissimilarity(self, X, Y, X_batch_size=50, Y_batch_size=50):
        
        """
            Computes tanimoto dissimilarity between two vectors. 
        """
        n_features = X.shape[-1]
        if X.ndim == 1:
            X = X.reshape(-1, n_features)
        if Y.ndim == 1:
            Y = Y.reshape(-1, n_features)    
        tan_sim = []
        X_total_batches = X.shape[0] // X_batch_size + 1
        Y_total_batches = Y.shape[0] // Y_batch_size + 1
        for X_batch_i in range(X_total_batches):
            X_start_idx = X_batch_i*X_batch_size
            X_end_idx = min((X_batch_i+1)*X_batch_size, X.shape[0])
            X_batch = X[X_start_idx:X_end_idx,:].astype(np.float32)
            for Y_batch_i in range(Y_total_batches):
                Y_start_idx = Y_batch_i*Y_batch_size
                Y_end_idx = min((Y_batch_i+1)*Y_batch_size, Y.shape[0])
                Y_batch = Y[Y_start_idx:Y_end_idx,:].astype(np.float32)
                
                # adapted from: https://github.com/deepchem/deepchem/blob/2531eca8564c1dc68910d791b0bcd91fd586afb9/deepchem/trans/transformers.py#L752
                numerator = np.dot(X_batch, Y_batch.T).flatten() # equivalent to np.bitwise_and(X_batch, Y_batch), axis=1)
                denominator = n_features - np.dot(1-X_batch, (1-Y_batch).T).flatten() # np.sum(np.bitwise_or(X_rep, Y_rep), axis=1)
                
                tan_sim.append(numerator / denominator)
        tan_sim = np.hstack(tan_sim)
        return 1.0 - tan_sim
    
    def calculate_diversity(self, X):
        ''' Calculate the diversity of a point relative to the rest of observed points -- helper function to the eval_function_w_diversity'''
        dissimilarity = self.tanimoto_dissimilarity(X, self.observed_df[self.feature_columns].values).reshape(1, self.observed_df.shape[0])
        
        return np.average(dissimilarity)
    
    def scoring_function(self, row):
        '''Scoring function for molecules.'''
        # alpha = 0.7
        # beta = -0.1
        # delta = 0.3
        alpha = 1.0
        beta = 0
        delta = 0.1
        
        activity = row['Predicted_Activity']
        uncertainty = row['Uncertainty']
        diversity = row[self.diversity_column] if self.diversity_column in row.index else 0
        
        score = alpha * activity + beta * uncertainty + delta * diversity
        return score
    
    def select_top_batched_mols(self, suggestions, n_top: int = 5):
        ''' Selects the top amount of molecules after oversampling the bayesian optimizer'''

        sorted_suggestions = suggestions.sort_values(by=[self.target_column], ascending=False)[:n_top]

        return sorted_suggestions
    
    def suggest_batch(self, n_suggestions: int = 5, 
                     diversity_weight: float = 0.3) -> pd.DataFrame:
        '''
        Suggest a batch of molecules efficiently with memory optimizations.
        '''
        print(f"\n=== Suggesting batch of {n_suggestions} molecules ===")
        print("Fitting the Optimizer.")
        
        start_fit = time.time()
        
        # Fit GP once
        self.fit_gp()
        
        fit_time = time.time() - start_fit
        self.timers['Fitting Time'].append(fit_time)
        print(f"Finished fitting the Optimizer.")
        print(f"Fitting Time: {fit_time:.2f}s")

        if self.pruning:
            print(f'Prefiltering Candidates from {len(self.candidate_df)} to {self.pruning_to_keep}')
            selected_global = self.prefilter_candidates(n_keep=self.pruning_to_keep)
            #self.candidate_df = self.candidate_df.iloc[selected_global]
            candidate_X = self.candidate_df.iloc[selected_global][self.feature_columns].values.astype(np.float32)
            candidate_indices_global = np.arange(len(self.candidate_df))
        else:
            candidate_X = self.candidate_df[self.feature_columns].values.astype(np.float32)
            candidate_indices_global = np.arange(len(self.candidate_df))
        
        # means, stds = self.get_posterior_stats_chunked(candidate_X)
        
        # Exclude already observed points
        is_new = self._find_unobserved_chunked(candidate_X)
        valid_indices = np.where(is_new)[0]
        
        if len(valid_indices) < n_suggestions:
            print(f"Warning: Only {len(valid_indices)} unobserved candidates remaining")
            n_suggestions = len(valid_indices)

        acq_start = time.time()
        X_valid_np = candidate_X[valid_indices]  # still need this for LP loop later
        n_valid = len(X_valid_np)
        
        mean_norm = np.zeros(n_valid, dtype=np.float64)
        std_norm = np.zeros(n_valid, dtype=np.float64)

        process = psutil.Process()
        print(f"Before posterior: {process.memory_info().rss / 1e9:.2f} GB")
        # Compute acquisition in chunks
        print(f"Computing posterior over {n_valid} candidates in chunks of {self.chunk_size}...")
        for i in range(0, n_valid, self.chunk_size):
            end_idx = min(i + self.chunk_size, n_valid)
            X_chunk = torch.from_numpy(
                X_valid_np[i:end_idx]
            ).double().to(self.device)
            
            with torch.no_grad():
                posterior = self.model.posterior(X_chunk.unsqueeze(-2))
                mean_norm[i:end_idx] = posterior.mean.squeeze(-1).squeeze(-1).cpu().numpy()
                std_norm[i:end_idx] = posterior.variance.sqrt().squeeze(-1).squeeze(-1).cpu().numpy()
            
            # Clean up GPU memory between chunks if using CUDA
            if self.device.type == 'cuda':
                torch.cuda.empty_cache()
            
            # Progress indicator for large candidate sets
            if n_valid > 50000 and (i // self.chunk_size) % 20 == 0 and i > 0:
                print(f"  Posterior progress: {end_idx}/{n_valid}")

        acq = mean_norm + np.sqrt(self.beta) * std_norm
        acq_time = time.time() - acq_start
        print(f"Acquisition computation time: {acq_time:.2f}s")
        print(f"After posterior: {process.memory_info().rss / 1e9:.2f} GB")
        
        # acq_values = self.acquisition_chunked(candidate_X[valid_indices])
        
        # Greedy batch selection with diversity
        selected_indices = []
        remaining_indices = list(range(len(valid_indices)))

        X_valid_np = candidate_X[valid_indices]
        norms = X_valid_np.sum(axis=1)

        max_sim = np.zeros(len(valid_indices), dtype=np.float32)
        
        lp_start = time.time()

        for k in range(n_suggestions):

            penalty = (1.0 - max_sim) ** self.lp_gamma
            penalized_acq = acq * penalty
            if(selected_indices):
                penalized_acq[selected_indices] = -np.inf 

            best = int(np.argmax(penalized_acq))
            selected_indices.append(best)

            if k < n_suggestions -1:
                x_sel = X_valid_np[best]

                dot = X_valid_np @ x_sel
                sim_to_new = dot / (norms + norms[best] - dot + 1e-8)
                max_sim = np.maximum(max_sim, sim_to_new)

            if((k+1) % 50 == 0):
                print(f"LP progress: {k+1}/{n_suggestions}")

        lp_time = time.time() - lp_start
        print(f'LP Loop Time: {lp_time:.2f}s')
        
        # if(self.oversampling_method == 'bayesian'):
        #     bayesian_selected = self.oversampling_amount

        # elif(self.oversampling_method == 'random'):
        #     ## Randomly sample a larger amount of points
        #     remaining_indices = random.sample(valid_indices, self.oversampling_amount)
        #     bayesian_selected = n_suggestions

        # for i in range(bayesian_selected):
        #     # if i == 0:
        #     #     best_idx = np.argmax(acq_values[remaining_indices])
        #     # else:
        #     #     scores = acq_values[remaining_indices].copy()
                
        #     #     best_idx = np.argmax(scores)

        #     best_idx = np.argmax(acq_values[remaining_indices])
            
        #     selected_indices.append(remaining_indices[best_idx])
        #     remaining_indices.pop(best_idx)
        
        # Get selected molecules
        # final_indices = valid_indices[selected_indices]
        # suggestions = self.candidate_df.iloc[final_indices].copy()
        final_local_indices = valid_indices[selected_indices]
        final_indices = candidate_indices_global[final_local_indices]
        suggestions = self.candidate_df.iloc[final_indices].copy()
        
        # Batch RF prediction instead of loop
        no_positives = False
        print("Computing activity predictions...")
        
        if(self.activity_predictor == 'forest'):
            predictions = self.predict_probability(data=candidate_X[final_indices], use_dataframe=True)
        elif(self.activity_predictor == 'chemprop'):
            predictions = self.predict_probability(data=self.candidate_df.iloc[final_indices], use_dataframe=True)

        # if(self.activity_predictor == 'forest'):
        #     try:
        #         rf_predictions = self.rf.predict_proba(candidate_X[final_indices])[:, 1]
        #     except:
        #         no_positives = True
        #         rf_predictions = self.rf.predict_proba(candidate_X[final_indices])[:, 0]
        #     if(no_positives):
        #         print('Random Forest has no positive training samples. ')
        
        # Calculate diversity for each suggestion

        diversities = np.array([self.calculate_diversity(candidate_X[idx]) for idx in final_indices])
        selected_means = mean_norm[selected_indices] * self.y_std + self.y_mean
        selected_stds = std_norm[selected_indices] * self.y_std

        X_final = X_valid_np[selected_indices]
        final_norms = norms[selected_indices]
        final_dot = X_final @ X_final.T
        final_union = final_norms[:, None] + final_norms[None, :] - final_dot
        final_tan = final_dot / (final_union + 1e-8)
        iu = np.triu_indices(len(selected_indices), k=1)
        within_batch_tan = final_tan[iu]
        
        # Add comprehensive prediction info
        suggestions['Predicted_Activity'] = predictions
        suggestions['Utility_Score'] = selected_means
        suggestions['Uncertainty'] = selected_stds
        suggestions[self.diversity_column] = diversities
        # suggestions['Acquisition_Score'] = acq_values[selected_indices]
        suggestions[self.target_column] = selected_means
        
        # Apply scoring function
        for idx in suggestions.index:
            suggestions.at[idx, self.target_column] = self.scoring_function(suggestions.loc[idx])

        ## Select the top N molecules by score from scoring function
        # if(len(suggestions) > n_suggestions):
        #     print(f'Filtering down from {bayesian_selected} to {n_suggestions}')
        #     suggestions = self.select_top_batched_mols(suggestions=suggestions, n_top=n_suggestions)
        
        self.pending_suggestions = suggestions.copy()
        
        print(f"\nSelected {len(suggestions)} molecules via LP (gamma={self.lp_gamma})")
        print(f"Mean GP predicted activity: {selected_means.mean():.3f}")
        print(f"Mean GP uncertainty: {selected_stds.mean():.3f}")
        print(f"Mean RF/Chemprop predicted activity: {predictions.mean():.3f}")
        print(f"Within-batch Tanimoto: mean={within_batch_tan.mean():.3f}, "
            f"max={within_batch_tan.max():.3f}, "
            f"%>0.4={(within_batch_tan > 0.4).mean()*100:.1f}%")
        
        self.timers['Batch Suggestion Time'].append(time.time() - start_fit)
        
        # Force garbage collection
        gc.collect()
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
        
        return suggestions
    
    def updated_candidate_df(self, new_candidate_df: pd.DataFrame):

        self.candidate_df = new_candidate_df
    
    def update_with_selected_subset(self, selected_molecules: pd.DataFrame) -> None:
        '''Update BO with the subset that was actually evaluated.'''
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
        #self.update_rf()
        self.update_predictors()

        if(self.filtering == 'nn' and len(self.training_data) >= 20):
            self.train_neural_network(num_epochs=30)
        
        self.timers['Update Model Time'].append(time.time() - update_start_time)
        
        # Force garbage collection
        gc.collect()

    def prefilter_candidates(self, n_keep: int = 10000) -> np.ndarray:
        '''
        Pre-filter candidates using fast heuristics before GP prediction.
        
        Returns:
        - Indices of candidates to keep
        '''
        print(f"\n=== Pre-filtering candidates ===")
        start_time = time.time()
        
        candidate_X = self.candidate_df[self.feature_columns].values.astype(np.float32)
        n_total = len(candidate_X)
        
        # Exclude already observed
        is_new = self._find_unobserved_chunked(candidate_X)
        valid_indices = np.where(is_new)[0]
        
        print(f"Total candidates: {n_total}")
        print(f"Unobserved candidates: {len(valid_indices)}")
        
        if len(valid_indices) <= n_keep:
            print(f"No pre-filtering needed (all candidates will be scored)")
            return valid_indices
        
        # Use RF to quickly score candidates
        if(self.filtering == 'rf'):
            print(f"Using RF to score {len(valid_indices)} candidates...")
            rf_start = time.time()
            
            try:
                rf_scores = self.rf.predict_proba(candidate_X[valid_indices])[:, 1]
            except:
                ### Catching cases with no positive values
                rf_scores = self.rf.predict_proba(candidate_X[valid_indices])[:, 0]
            
            rf_time = time.time() - rf_start
            print(f"RF scoring completed in {rf_time:.1f}s ({rf_time/len(valid_indices)*1000:.2f}ms per candidate)")
            
            # Keep top N by RF score + some random exploration
            n_top = int(n_keep * 0.9)  # 90% best by RF
            n_random = n_keep - n_top   # 10% random exploration
            
            top_indices = np.argsort(rf_scores)[-n_top:]

        elif(self.filtering == 'nn'):
            print(f"Computing NN predictions for {len(valid_indices)} candidates...")
            nn_scores = self.predict_with_nn(valid_indices)
            
            # Conservative filtering: top 90% by NN + 10% random
            n_top = int(n_keep * 0.9)
            n_random = n_keep - n_top
            
            top_indices = np.argsort(nn_scores)[-n_top:]
        
        # Random exploration from remaining
        remaining = np.setdiff1d(np.arange(len(valid_indices)), top_indices)
        if len(remaining) > n_random:
            random_indices = np.random.choice(remaining, n_random, replace=False)
        else:
            random_indices = remaining
        
        selected_local = np.concatenate([top_indices, random_indices])
        selected_global = valid_indices[selected_local]
        
        total_time = time.time() - start_time
        print(f"Pre-filtering completed in {total_time:.1f}s")
        print(f"Kept {len(selected_global)}/{len(valid_indices)} candidates ({len(selected_global)/len(valid_indices)*100:.1f}%)")
        print(f"  - Top scores: {n_top}")
        print(f"  - Random exploration: {len(random_indices)}")
        
        #return self.candidate_df.iloc[selected_global]
        return selected_global
    
    ## ============================ Fix all the methods about NN below ================================
    def intitalize_nn(self, nn_hidden_dims : List[int] = [512,256,128], learning_rate: float = 0.001):

        self.nn = StandardNN(input_dim=len(self.feature_columns), hidden_dims=nn_hidden_dims).to(self.device)
        self.optimizer_nn = torch.optim.Adam(self.nn.parameters(), lr=learning_rate)
        self.criterion = nn.BCELoss()

        self.nn_trained = False

    def train_neural_network(self, num_epochs: int = 50, batch_size: int = 32):
        '''
        Train the neural network on observed data.
        '''
        if len(self.training_data) < 10:
            print("Not enough training data to train neural network (need >10)")
            return
        
        print(f"\n=== Training Neural Network ===")
        print(f"Training samples: {len(self.training_data)}")
        print(f"Epochs: {num_epochs}")
        
        self.nn.train()

        # Convert data to torch tensors
        X = torch.from_numpy(self.training_data[self.feature_columns].to_numpy(dtype=np.float32)).to(self.device)

        y = torch.from_numpy(self.training_data[self.true_column].to_numpy(dtype=np.float32)).to(self.device).unsqueeze(-1) 

        if(len(X) < batch_size):
            batch_size = max(2, len(X) // 2)
        
        # Standard NN with fingerprints
        # X = torch.tensor(
        #     self.training_data[self.feature_columns].values,
        #     dtype=torch.float32,
        #     device=self.device
        # )
        # y = torch.tensor(
        #     pd.to_numeric(self.training_data[self.true_column], errors='coerce').values,
        #     dtype=torch.float32,
        #     device=self.device
        # ).unsqueeze(1)
        
        # Training loop
        for epoch in range(num_epochs):
            epoch_loss = 0.0
            num_batches = 0

            indices = torch.randperm(len(X))
            X_shuffled = X[indices]
            y_shuffled = y[indices]
            
            # Mini-batch training
            for i in range(0, len(X), batch_size):
                batch_X = X_shuffled[i:i+batch_size]
                batch_y = y_shuffled[i:i+batch_size]

                if(len(batch_X) < 2):
                    continue
                
                # Forward pass
                self.optimizer_nn.zero_grad()
                predictions = self.nn(batch_X)
                loss = self.criterion(predictions, batch_y)
                
                # Backward pass
                loss.backward()
                self.optimizer_nn.step()
                
                epoch_loss += loss.item()
                num_batches += 1
            
            if num_batches > 0 and (epoch + 1) % 10 == 0:
                avg_loss = epoch_loss / num_batches
                print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")
        
        self.nn_trained = True
        print("Neural network training complete!\n")
    
    def predict_with_nn(self, indices: np.ndarray, batch_size: int = 1000) -> np.ndarray:
        '''
        Get predictions from neural network for given candidate indices.
        
        Returns:
        - predictions: numpy array of predicted probabilities
        '''
        if not self.nn_trained:
            print("WARNING: Neural network not trained yet. Training now...")
            self.train_neural_network()
        
        self.nn.eval()
        predictions = []
        
        with torch.no_grad():
            # Standard NN: process fingerprints
            for i in range(0, len(indices), batch_size):
                batch_indices = indices[i:i+batch_size]
                batch_X = torch.tensor(
                    self.candidate_df.iloc[batch_indices][self.feature_columns].values,
                    dtype=torch.float32,
                    device=self.device
                )
                batch_preds = self.nn(batch_X).cpu().numpy().flatten()
                predictions.extend(batch_preds)
        
        return np.array(predictions)
    
    def get_timer(self):
        '''Returns the timers calculated from the model.'''
        return self.timers
    
    def save_model(self, filepath, compress: int = 3) -> None:
        '''Save the optimizer state.'''
        chemprop_config = None
        if self.chemprop_model is not None:
            chemprop_config = {
                'smiles_column': self.chemprop_model.smiles_column,
                'target_column': self.chemprop_model.target_column,
                'random_seed': self.chemprop_model.random_seed
                    if hasattr(self.chemprop_model, 'random_seed') else self.random_state,
            }

        state = {
            'candidate_df': self.candidate_df,
            'feature_columns': self.feature_columns,
            'target_column': self.target_column,
            'initialization_data': self.initialization_data,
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
            'chemprop_config': chemprop_config,
            'timers': self.timers,
            'observed_df': self.observed_df,
            'pruning' : self.pruning,
            'pruning_to_keep' : self.pruning_to_keep,
            'oversampling_method' : self.oversampling_method,
            'oversampling_amount' : self.oversampling_amount,
            'lp_gamma' : self.lp_gamma,
            'uncertainties': self.uncertainties,
            'model_state': self.model.state_dict() if self.model is not None else None,
            'chunk_size': self.chunk_size,
            'comparison_chunk_size': self.comparison_chunk_size,
            'activity_predictor' : self.activity_predictor,
        }
        dump(state, filepath, compress=compress)
    
    @classmethod
    def load_model(cls, filepath) -> 'BatchedBayesianOptimizer':
        '''Load an optimizer from a saved file.'''
        state = load(filepath)
        
        optimizer = cls(
            candidate_df=state['candidate_df'],
            feature_columns=state['feature_columns'],
            target_column=state['target_column'],
            smiles_column=state['smiles_column'],
            true_column=state['true_column'],
            training_data=state['training_data'],
            initialization_data=state['initialization_data'],
            diversity_column=state['diversity_column'],
            fingerprint_length=state['fingerprint_length'],
            acquisition_func=state['acquisition_func'],
            xi=state['xi'],
            beta=state.get('beta', 2.0),
            random_state=state['random_state'],
            chunk_size=state.get('chunk_size', 1000),
            pruning=state.get('pruning', False),
            pruning_amount = state.get('pruning_to_keep', 10000),
            oversampling_method = state.get('oversampling_method', 'bayesian'),
            oversampling_amount = state.get('oversampling_amount', 250),
            lp_gamma = state.get('lp_gamma', 1.0),
            comparison_chunk_size=state.get('comparison_chunk_size', 5000),
            activity_predictor=state.get('activity_predictor', 'forest')
        )
        
        optimizer.observed_df = state['observed_df']
        optimizer.uncertainties = state['uncertainties']
        optimizer.fpgen = AllChem.GetRDKitFPGenerator(fpSize=state['fingerprint_length'])
        optimizer.rf = state['rf']
        # Reconstruct ChempropObject from config and retrain
        chemprop_config = state.get('chemprop_config')
        if chemprop_config is not None:
            optimizer.chemprop_model = ChempropObject(
                smiles_column=chemprop_config['smiles_column'],
                target_column=chemprop_config['target_column'],
                random_seed=chemprop_config.get('random_seed', state['random_state']),
            )
            # Retrain on the saved training data
            print("Retraining ChempropObject from checkpoint config...")
            optimizer.chemprop_model.train_model(optimizer.training_data)


        optimizer.timers = state['timers']
        
        # Restore model state if it exists
        if state['model_state'] is not None and len(optimizer.observed_df) > 0:
            optimizer.fit_gp()
            optimizer.model.load_state_dict(state['model_state'])
        
        optimizer.rng = np.random.RandomState(state['random_state'])
        
        return optimizer


def log_memory_usage(label=""):
    '''Log current memory usage.'''
    try:
        import psutil
        import os
        process = psutil.Process(os.getpid())
        mem_gb = process.memory_info().rss / 1024**3
        print(f"[MEMORY] {label}: {mem_gb:.2f} GB")
        return mem_gb
    except ImportError:
        print("[MEMORY] psutil not installed. Run: pip install psutil")
        return None
    

class StandardNN(nn.Module):
    '''
    Standard feedforward neural network for fingerprint-based prediction.
    '''
    def __init__(self, 
                 input_dim: int = 1024,
                 hidden_dims: List[int] = [512, 256, 128],
                 dropout: float = 0.2,
                 use_batch_norm: bool = True):  # ← ADD THIS PARAMETER
        super().__init__()
        
        self.use_batch_norm = use_batch_norm 
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            
            if use_batch_norm: 
                layers.append(nn.BatchNorm1d(hidden_dim))
            
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        # Output layer (unchanged)
        layers.extend([
            nn.Linear(prev_dim, 1),
            nn.Sigmoid()
        ])
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)