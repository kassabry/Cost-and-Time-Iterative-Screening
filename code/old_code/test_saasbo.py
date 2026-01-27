import pandas as pd
import numpy as np
from SAASBO import BayesianOptimizer

if __name__ == '__main__':

    optimizer = BayesianOptimizer(
        candidate_df=new_fingerprints,
        feature_columns=[f'pos_{i+1}' for i in range(fp_length)],
        target_column='Activity_Uncertainty',
        smiles_column = smiles_column,
        training_data = training_fp,
        true_column=target_name,
        acquisition_func='ucb',
        random_state=seed
    )
    if(current_iteration == 0):
        results, uncertainties = optimizer.optimize(n_iter=bo_points,
            initial_samples=bo_points_initialized  # Set to None if you want to provide your own initial points
        )
    else:
        results, uncertainties = optimizer.optimize(n_iter=bo_points,
            initial_samples=None  
        )

    optimizer.update_true_values(update_frame=bandit_results)
    optimizer.update_rf()
        