import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from scipy.stats import norm
from sklearn.ensemble import RandomForestClassifier
from typing import Optional, Tuple, List, Union
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from joblib import dump, load
from collections import Counter

''' Initialize a separate observed df for each round so the diversity calculations aren't super long and potentially take a random set of molecules from each iteration
and add them to a representative set so the molecules can be compared to previous runs without breaking the bank'''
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
                 random_state: Optional[int] = None):
        """
        Bayesian Optimizer that works with pandas DataFrames.
        
        Parameters:
        - candidate_df: DataFrame containing all possible candidate points
        - feature_columns: List of column names to use as features
        - target_column: Name of column containing target values
        - acquisition_func: 'ei' for expected improvement or 'ucb' for upper confidence bound
        - xi: Exploration-exploitation trade-off parameter
        - random_state: Random seed for reproducibility
        """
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
        self.random_state = random_state
        self.rng = np.random.RandomState(random_state)
        self.rf = RandomForestClassifier(n_estimators=8000, max_features='log2', min_samples_leaf=1, class_weight='balanced')

        self.fpgen = AllChem.GetRDKitFPGenerator(fpSize=fingerprint_length)
        
        # Initialize tracking attributes
        self.observed_df = pd.DataFrame(columns=candidate_df.columns)
        self.iteration_observed_df = pd.DataFrame(columns=candidate_df.columns)
        self.representative_df = pd.DataFrame(columns=candidate_df.columns)

        self.uncertainties = []
        self.gp = None
        
    def save_model(self, filepath, compress: int = 3) -> None:
        """
        Save the current state of the optimizer to a file using joblib.
        
        Parameters:
        - filepath: Path to save the model (recommended extension: .joblib)
        - compress: Compression level (0-9), higher values compress more but are slower
        """
        # Prepare the state dictionary
        state = {
            'candidate_df': self.candidate_df,
            'feature_columns': self.feature_columns,
            'target_column': self.target_column,
            'smiles_column' : self.smiles_column,
            'true_column' : self.true_column,
            'training_data' : self.training_data,
            'diversity_column' : self.diversity_column,
            'fingerprint_length' : self.fingerprint_length,
            'acquisition_func': self.acquisition_func,
            'xi': self.xi,
            'random_state': self.random_state,
            'rf' : self.rf,
            'observed_df': self.observed_df,
            'uncertainties': self.uncertainties,
            'gp': self.gp,  # joblib handles sklearn models better than pickle
        }
        
        # Save with joblib
        dump(state, filepath, compress=compress)

    @classmethod
    def load_model(cls, filepath) -> 'BayesianOptimizer':
        """
        Load an optimizer from a saved file using joblib.
        
        Parameters:
        - filepath: Path to the saved model file
        
        Returns:
        - Reconstructed BayesianOptimizer instance
        """
        # Load with joblib
        state = load(filepath)
        
        # Create new optimizer instance
        optimizer = cls(
            candidate_df=state['candidate_df'],
            feature_columns=state['feature_columns'],
            target_column=state['target_column'],
            smiles_column = state['smiles_column'],
            true_column = state['true_column'],
            training_data = state['training_data'],
            diversity_column = state['diversity_column'],
            fingerprint_length = state['fingerprint_length'],
            acquisition_func=state['acquisition_func'],
            xi=state['xi'],
            random_state=state['random_state']
        )
        
        # Restore state
        optimizer.observed_df = state['observed_df']
        optimizer.uncertainties = state['uncertainties']
        optimizer.gp = state['gp']
        optimizer.fpgen = AllChem.GetRDKitFPGenerator(fpSize=state['fingerprint_length'])
        optimizer.rf = state['rf']
    
        # Reinitialize random state
        optimizer.rng = np.random.RandomState(state['random_state'])
        
        return optimizer
    
    def initialize_random(self, n_samples: int = 5) -> None:
        """Initialize with random samples from the candidate DataFrame."""
        if n_samples <= 0:
            raise ValueError("n_samples must be positive")
        if n_samples > len(self.candidate_df):
            raise ValueError("n_samples cannot exceed available candidates")
            
        initial_samples = self.candidate_df.sample(n_samples, random_state=self.rng)
        self.observed_df = initial_samples.copy()
        
    def initialize_with_data(self, observed_data: pd.DataFrame) -> None:
        """Initialize with specific observed data."""
        if not all(col in observed_data.columns for col in self.candidate_df.columns):
            raise ValueError("Observed data must contain same columns as candidate data")
        self.observed_df = observed_data.copy()
        
    def fit_gp(self) -> None:
        """Fit the Gaussian Process model to observed data."""
        if len(self.observed_df) == 0:
            raise RuntimeError("No observations available. Initialize first.")
            
        kernel = ConstantKernel(1.0) * RBF(length_scale=1.0)
        self.gp = GaussianProcessRegressor(
            kernel=kernel,
            alpha=1e-4,
            normalize_y=True,
            n_restarts_optimizer=10,
            random_state=self.random_state
        )
        
        X = self.observed_df[self.feature_columns].values
        y = self.observed_df[self.target_column].values
        self.gp.fit(X, y)
    
    def acquisition(self, X: np.ndarray) -> np.ndarray:
        """Compute acquisition function values."""
        X = X.reshape(-1, len(self.feature_columns)) if len(X.shape) == 1 else X
        
        y_mean, y_std = self.gp.predict(X, return_std=True)
        y_mean = y_mean.reshape(-1, 1)
        y_std = y_std.reshape(-1, 1)
        
        y_best = self.observed_df[self.target_column].max()
        
        if self.acquisition_func == 'ei':
            improvement = y_mean - y_best - self.xi
            z = improvement / y_std
            ei = improvement * norm.cdf(z) + y_std * norm.pdf(z)
            ei[y_std == 0] = 0
            return ei.flatten()
            
        elif self.acquisition_func == 'ucb':
            beta = 2.0
            return (y_mean + beta * y_std).flatten()
        else:
            raise ValueError(f"Unknown acquisition function: {self.acquisition_func}")
            
    
    def update_rf(self):
        " Update the Random Forest model that will be used to predict activity. "
        # y = pd.to_numeric(self.training_data[self.true_column], errors='coerce').astype(int).to_numpy()
        # print('Len of X: %s'%(len(self.training_data[self.feature_columns].values.reshape(len(self.training_data[self.feature_columns].values),-1))))
        # #print('Len of X: %s'%(len(self.training_data[self.feature_columns].values)))
        # print('Y: %s'%(y))
        # print('Len of Y: %s'%(y))
        # print('Categories: %s'%(Counter(y)))

        #self.rf.fit(self.training_data[self.feature_columns].values, np.array(self.training_data[self.true_column].values))
        self.rf.fit(self.training_data[self.feature_columns].values.reshape(len(self.training_data[self.feature_columns].values),-1), pd.to_numeric(self.training_data[self.true_column], errors='coerce').astype(int).to_numpy())

    def eval_function(self, X, uncertainty):
        " Define the base eval function balancing activity and uncertainty. " 
        ## Very basic in its initial function 
        alpha = 1.0
        beta = -0.1
        
        return alpha*(self.rf.predict_proba(X[self.feature_columns].values.reshape(1,-1))[0][1]) + beta*(uncertainty)

    # def calculate_diversity(self, X):
    #     ''' Calculate the diversity of a point relative to the rest of observed points -- helper function to the eval_function_w_diversity'''
    #     observed_mols = [Chem.MolFromSmiles(smi) for smi in self.observed_df[self.smiles_column].values]
    #     X_mol = Chem.MolFromSmiles(X[self.smiles_column])
    #     observed_fps = [self.fpgen.GetFingerprint(x) for x in observed_mols]
    #     X_fps = self.fpgen.GetFingerprint(X_mol)

    #     X_sim = DataStructs.BulkTanimotoSimilarity(X_fps, observed_fps)
    #     X_diversity = np.average([1 - x for x in X_sim])

    #     return X_diversity
    
    # def update_similarities(self):
    #     ''' Update the similarities column of the observed points as they are chosen '''
    #     ### Some redundancies with recalculating fingerprints and mols
    #     observed_mols = [Chem.MolFromSmiles(smi) for smi in self.observed_df[self.smiles_column].values]
    #     observed_fps = [self.fpgen.GetFingerprint(x) for x in observed_mols]
    #     diversities = []
    #     for i in range(len(observed_fps)):
    #         temp_diversity = []
    #         for j in range(len(observed_fps)):
    #             if(i != j):
    #                 temp_diversity.append(1 - DataStructs.TanimotoSimilarity(observed_fps[i], observed_fps[j]))
    #         diversities.append(np.average(temp_diversity)) ## 1 - sim for diversity

    #     #print(temp_sims)
    #     self.observed_df[self.diversity_column] = diversities

    # def get_iteration_diversities(self):
    #     '''Get the diversity matrix for iteration diversities'''
    #     observed_mols = [Chem.MolFromSmiles(smi) for smi in self.iteration_observed_df[self.smiles_column].values]
    #     observed_fps = [self.fpgen.GetFingerprint(x) for x in observed_mols]
    #     diversities = []
    #     for i in range(len(observed_fps)):
    #         temp_diversity = []
    #         for j in range(len(observed_fps)):
    #             if(i != j):
    #                 temp_diversity.append(1 - DataStructs.TanimotoSimilarity(observed_fps[i], observed_fps[j]))
    #         diversities.append(np.average(temp_diversity)) ## 1 - sim for diversity

    #     self.iteration_observed_df[self.diversity_column] == diversities


    def calculate_diversity(self, X):
        ''' Calculate the diversity of a point relative to the rest of observed points -- helper function to the eval_function_w_diversity'''
        dissimilarity = self.tanimoto_dissimilarity(X[self.feature_columns].values, 
                                                    self.observed_df[self.feature_columns].values).reshape(1, self.observed_df.shape[0])
        
        return np.average(dissimilarity)
    
    def update_similarities(self):
        ''' Update the similarities column of the observed points as they are chosen '''
        ## Potentially cache the similarites at a later date
        dissimilarity = self.tanimoto_dissimilarity(self.observed_df[self.feature_columns].values, 
                                                    self.observed_df[self.feature_columns].values).reshape(self.observed_df.shape[0], self.observed_df.shape[0])
        row_dissimilarity = [np.average(row) for row in dissimilarity]

        self.observed_df[self.diversity_column] = row_dissimilarity

    def update_iteration_similarities(self):
        ''' Update the similarities column of the observed points as they are chosen '''
        ## Potentially cache the similarites at a later date
        dissimilarity = self.tanimoto_dissimilarity(self.iteration_observed_df[self.feature_columns].values, 
                                                    self.iteration_observed_df[self.feature_columns].values).reshape(self.iteration_observed_df.shape[0], self.iteration_observed_df.shape[0])
        row_dissimilarity = [np.average(row) for row in dissimilarity]

        self.iteration_observed_df[self.diversity_column] = row_dissimilarity
        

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
            X_batch = X[X_start_idx:X_end_idx,:]
            for Y_batch_i in range(Y_total_batches):
                Y_start_idx = Y_batch_i*Y_batch_size
                Y_end_idx = min((Y_batch_i+1)*Y_batch_size, Y.shape[0])
                Y_batch = Y[Y_start_idx:Y_end_idx,:]
                
                # adapted from: https://github.com/deepchem/deepchem/blob/2531eca8564c1dc68910d791b0bcd91fd586afb9/deepchem/trans/transformers.py#L752
                numerator = np.dot(X_batch, Y_batch.T).flatten() # equivalent to np.bitwise_and(X_batch, Y_batch), axis=1)
                denominator = n_features - np.dot(1-X_batch, (1-Y_batch).T).flatten() # np.sum(np.bitwise_or(X_rep, Y_rep), axis=1)
                
                tan_sim.append(numerator / denominator)
        tan_sim = np.hstack(tan_sim)
        return 1.0 - tan_sim

            
    def eval_function_w_diversity(self, X, uncertainty):
        ''' Define a base evaluation function with balancing activity, uncertainty, and added diversity. ''' 
        alpha = 0.7
        beta = -0.1
        delta = 0.4

        return min(alpha*(self.rf.predict_proba(X[self.feature_columns].values.reshape(1,-1))[0][1]) + beta*(uncertainty) + delta*(self.calculate_diversity(X)), 1) 

    def train_rf(self, X, Y):
        " Train the RF model to be used as the true objective function in prediction. "

        self.rf.fit(X, Y)

    def sample_predict(self, X):
        " Predict an activity for an X (or set) and then train on the true values for that X . "
        #pred_Y = self.rf.predict_proba(X[self.feature_columns.values].reshape(1,-1))[0][1]
        self.rf.fit(X[self.feature_columns].values, X[self.target_column].values)
        #return pred_Y

    
    def take_representative_sample(self, num_samples=5):
        ''' Take representative samples for simpler diversity calculations '''

        self.get_iteration_diversities()
        self.iteration_observed_df.sort_values(by=[self.diversity_column], ascending=False)

        self.representative_df = pd.concat([self.representative_df, self.iteration_observed_df.loc[:num_samples]])


    def suggest_next_point(self) -> Tuple[pd.Series, float]:
        """Suggest next point to evaluate and its uncertainty."""
        self.fit_gp()
        
        candidate_X = self.candidate_df[self.feature_columns].values
        means, stds = self.gp.predict(candidate_X, return_std=True)
        acq_values = self.acquisition(candidate_X)
        
        # Exclude already observed points
        observed_X = self.observed_df[self.feature_columns].values
        is_new = ~np.any(np.all(candidate_X[:, None] == observed_X, axis=-1), axis=1)
        valid_indices = np.where(is_new)[0]
        
        if len(valid_indices) == 0:
            raise RuntimeError("No unobserved candidates remaining")
            
        best_idx = valid_indices[np.argmax(acq_values[valid_indices])]
        next_point = self.candidate_df.iloc[best_idx]
        uncertainty = stds[best_idx]
        
        return next_point, uncertainty
    
    def add_observation(self, new_point: pd.Series) -> None:
        """Add a new observation to the dataset."""
        if not all(col in new_point.index for col in self.candidate_df.columns):
            raise ValueError("New point must contain all columns from candidate data")
        self.observed_df = pd.concat([self.observed_df, new_point.to_frame().T], ignore_index=True)

    def add_iteration_observation(self, new_point: pd.Series) -> None:
        """Add a new observation to the dataset."""
        if not all(col in new_point.index for col in self.candidate_df.columns):
            raise ValueError("New point must contain all columns from candidate data")
        self.iteration_observed_df = pd.concat([self.iteration_observed_df, new_point.to_frame().T], ignore_index=True)

    def get_indices_of_update(self, update_frame):
        ''' Gets the indices of the values in the observed dataframe for easier updates'''
        # updated_smiles_list = list(update_frame['SMILES'])
        # matching_indices = self.observed_df[self.observed_df['SMILES'].isin(updated_smiles_list)]
        # print('Matching Inidices: %s'%(matching_indices))

        matching_indices = update_frame[self.mol_index_column].values

        ix = np.array(matching_indices, dtype=int)
        ix = ix[(ix >= 0) & (ix < len(self.iteration_observed_df))]  # clamp to valid range
        self.iteration_observed_df = self.iteration_observed_df.drop(self.iteration_observed_df.index[ix])

        
        ''' Getting indices of those not chosen '''
        #self.iteration_observed_df.drop(matching_indices, axis='index', inplace=True)
        non_matching_indices = self.observed_df.index[self.observed_df[self.smiles_column].eq(self.iteration_observed_df[self.smiles_column])]
        #print('Non Matching: %s'%(non_matching_indices))

        return matching_indices, non_matching_indices

    def update_true_values(self, update_frame):
        ''' Updates the Bayesian Optimizer after every run to learn from the true values'''
        
        new_values = self.get_true_values(update_frame)
        indices, non_matching_indices = self.get_indices_of_update(update_frame)

        self.observed_df.loc[indices, self.target_column] = new_values
        self.training_data = pd.concat([self.training_data, self.observed_df.loc[indices]]).reset_index(drop=True)
        # print('Training Data: %s'%(self.training_data))

        ## Dropping the molecules that weren't chosen and then resetting the index
        self.observed_df.drop(non_matching_indices, axis='index', inplace=True)
        self.observed_df.reset_index(drop=True)

        self.fit_gp()

    def get_true_values(self, update_frame):
        ''' Get the true values of the chosen dataframe for the update'''
        true_values = update_frame[self.true_column].tolist()
        return true_values
    
    def optimize(self, 
                 n_iter: int = 10,
                 initial_samples: Optional[int] = 5) -> Tuple[pd.DataFrame, List[float]]:
        """
        Run optimization process.
        
        Parameters:
        - eval_func: Function that takes a DataFrame row and returns target value
        - n_iter: Number of optimization iterations
        - initial_samples: Number of random samples for initialization (None to skip)
        
        Returns:
        - Tuple of (all observations, list of uncertainties at each step)
        """
        self.iteration_observed_df = pd.DataFrame(columns=self.candidate_df.columns)

        if initial_samples is not None:
            self.initialize_random(initial_samples)
            # Evaluate initial samples
            for _, row in self.observed_df.iterrows():
                ## Predict the row activity
                try:
                    rf_prediction = self.rf.predict_proba(row[self.feature_columns].values.reshape(1,-1))[0][1]
                except:
                    print('Random Forest saw 0 active molecules. Predictions will be inaccurate. ')
                    rf_prediction = self.rf.predict_proba(row[self.feature_columns].values.reshape(1,-1))[0][0]
                ## Assign to both iteration and observed dataframes
                #self.iteration_observed_df.at[row.name, self.target_column] = rf_prediction
                self.observed_df.at[row.name, self.target_column] = rf_prediction
            
            self.observed_df.reset_index(drop=True, inplace=True)

        for i in range(n_iter):
            try:
                next_point, uncertainty = self.suggest_next_point()
                y_next = self.eval_function_w_diversity(next_point, uncertainty)
                
                new_row = next_point.copy()
                new_row[self.target_column] = y_next
                # if(len(self.observed_df) == 0):
                #     new_row[self.mol_index_column] = 0
                # else:
                new_row[self.mol_index_column] = self.observed_df.index[-1] + 1 
                
                self.add_observation(new_row)
                self.add_iteration_observation(new_row)
                self.uncertainties.append(uncertainty)

                # Unsure where to update the similarities, but I'll put it here
                #self.update_similarities()

                print(f"Selected Point {i+1}:")
                #rint(f"Selected point: {next_point[self.feature_columns].astype(str).agg(''.join)}")
                print(f"Target value: {y_next:.3f}")
                print(f"Uncertainty: {uncertainty:.3f}\n")
                
            except RuntimeError as e:
                print(f"Stopping early: {str(e)}")
                break
        
        ''' Updates the average diversities of the observed set after selections have been made '''
        #self.update_similarities()
        self.update_iteration_similarities()
        #print(self.iteration_observed_df)

        self.observed_df.reset_index(inplace=True, drop=True)
        ### It already calculates the diversity of a suggeted point relative to every other already observed point so this would only be to calculate
        ### after the run has finished
        ## Take representative sample to store for easier diversity calculations
        #self.take_representative_sample()
        ## Update the observed diversities with the length of iterations
        #self.observed_df[self.diversity_column] = self.iteration_observed_df[self.diversity_column]
        #self.iteration_observed_df = pd.DataFrame(columns=self.candidate_df.columns)
        
        return self.iteration_observed_df, self.uncertainties