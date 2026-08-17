import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib.pyplot as plt
import matplotlib as mpl
import os
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
import joblib
import csv
import shutil
import math
import time

def get_iteration_cost(iteration, cost_type='varied'):
    '''Calculate the cost of an iteration based on different tiers so earlier iterations get less money'''
    ## For uniform costs
    if(cost_type == 'uniform'):
        tier_costs = [5000] 
    ## For tiered costs
    elif(cost_type == 'varied'):
        tier_costs = [2000, 5000, 10000, 20000, 50000] 
    ## For costs that are the entire budget
    elif(cost_type == 'total'):
        tier_costs = [100000]
    step = 5
    tier = iteration // step
    return tier_costs[tier] if tier < len(tier_costs) else tier_costs[-1] 


def read_checkpoint(checkpoint_dir, fp_length, target_name, stage2):
    ''' Read the checkpoint that was added after job finished. '''
    ## Seed
    seed = int(pd.read_csv(checkpoint_dir + 'seed.csv', header=0)['seed'].values[0])
    ## Combined Fingerprints for BO
    new_fingerprints = pd.read_csv(checkpoint_dir + 'new_fingerprints.csv', header=0)
    ## Training Data for RF
    training_data = pd.read_csv(checkpoint_dir + 'training_data.csv', header=0)
    train_x, train_y = get_train_target(training_data, fp_length, target_name)
    ## Reading in the Results
    all_results = pd.read_csv(checkpoint_dir + 'all_results.csv', header=0)
    #random_selected_df = pd.read_csv(checkpoint_dir + 'all_random_selection.csv', header=0)
    all_sampled_random  = pd.read_csv(checkpoint_dir + 'all_sampled_random.csv', header=0)
    sampled_random_df = pd.read_csv(checkpoint_dir + 'sampled_random.csv', header=0)
    with open(checkpoint_dir + "pos_retrieved.csv", "r", newline="") as f:
        reader = csv.reader(f)
        pos_retrieved = [row for row in reader]

    total_cost = int(pd.read_csv(checkpoint_dir + 'total_cost.csv', header=0)['cost'].values[0])
    total_uncertainties_df = pd.read_csv(checkpoint_dir + 'total_uncertainties.csv', header=0)
    total_uncertainties = total_uncertainties_df['Uncertainties'].values.tolist()
    total_iterations = total_uncertainties_df['Iteration'].values.tolist()
 
    ## Checkpoint 
    if(stage2 == 'bandit'):
        all_bandit = pd.read_csv(checkpoint_dir + 'all_bandit.csv', header=0)
        return seed, total_cost, new_fingerprints, train_x, train_y, all_results, all_sampled_random, sampled_random_df, pos_retrieved, all_bandit, total_uncertainties_df, total_uncertainties, total_iterations
    elif(stage2 == 'knapsack'):
        all_bo_knapsack = pd.read_csv(checkpoint_dir + 'all_bo_knapsack.csv', header=0)
        all_bo_knapsack_no_diversity = pd.read_csv(checkpoint_dir + 'all_bo_knapsack_no_diversity.csv', header=0)
        all_rand_knapsack = pd.read_csv(checkpoint_dir + 'all_rand_knapsack.csv', header=0)
        all_rand_knapsack_no_diversity = pd.read_csv(checkpoint_dir + 'all_rand_knapsack_no_diversity.csv', header=0)
        
        return seed, total_cost, new_fingerprints, train_x, train_y, all_results, all_sampled_random, sampled_random_df, pos_retrieved, all_bo_knapsack, all_bo_knapsack_no_diversity, all_rand_knapsack, all_rand_knapsack_no_diversity, total_uncertainties_df, total_uncertainties, total_iterations
    elif(stage2 == 'random'):
        all_bo_random = pd.read_csv(checkpoint_dir + 'all_bo_random.csv', header=0)
        all_double_random = pd.read_csv(checkpoint_dir + 'all_double_random.csv', header=0)

        return seed, total_cost, new_fingerprints, train_x, train_y, all_results, all_sampled_random, sampled_random_df, pos_retrieved, all_bo_random, all_double_random , total_uncertainties_df, total_uncertainties, total_iterations

    elif(stage2 == 'greedy_cost' or stage2 == 'greedy_activity'):
        all_greedy = pd.read_csv(checkpoint_dir + 'all_greedy.csv', header=0) 

        return seed, total_cost, new_fingerprints, train_x, train_y, all_results, all_sampled_random, sampled_random_df, pos_retrieved, all_greedy , total_uncertainties_df, total_uncertainties, total_iterations 


def sample_known_targets(df, target_name, batch_size, replacement=1, random_seed=None):
    pos_targets = df[df[target_name] == 1]
    neg_targets = df[df[target_name] == 0]
    # This way we can get the amount of positives within our test set we want 
    sampled_df = neg_targets.sample(n=batch_size, random_state=random_seed)
    #print(sampled_df.sample(n=replacement).index)
    sampled_df.drop(sampled_df.sample(n=replacement).index, inplace=True)
    #print(sampled_df)
    pos_sample = pos_targets.sample(n=replacement, random_state=random_seed)
    sampled_df = pd.concat([sampled_df, pos_sample])
    ## Shuffle the rows so positives are not just at the bottom
    sampled_df = sampled_df.sample(frac=1).reset_index(drop=True)
    '''
    if(sum(sampled_df[target_name]) == 0):
        sampled_df.drop(sampled_df.tail(replacement).index,inplace=True)
        pos_sample = pos_targets.sample(n=replacement, random_state=random_seed)
        #print(pos_sample)
        sampled_df = pd.concat([sampled_df, pos_sample])
    '''
    return sampled_df


def sample_known_targets_frac(df, target_name, sample_percent, replacement_percent, random_seed=None):
    pos_targets = df[df[target_name] == 1]
    neg_targets = df[df[target_name] == 0]
    # This way we can get the amount of positives within our test set we want 
    sampled_df = neg_targets.sample(frac=sample_percent, random_state=random_seed)
    #print(sampled_df.sample(n=replacement).index)
    sampled_df.drop(sampled_df.sample(frac=replacement_percent).index, inplace=True)
    #print(sampled_df)
    pos_sample = pos_targets.sample(frac=replacement_percent, random_state=random_seed)
    sampled_df = pd.concat([sampled_df, pos_sample])
    ## Shuffle the rows so positives are not just at the bottom
    sampled_df = sampled_df.sample(frac=1).reset_index(drop=True)

    return sampled_df

def string_to_dataframe_row(input_string):
    # Create a DataFrame from the string characters as separate columns
    df = pd.DataFrame([list(input_string)], columns=[f'pos_{i+1}' for i in range(len(input_string))])
    return df

def smiles_to_fp(dataframe, smiles_column, fp_length):
    ## Convert a SMILES string to a FP 
    try:
        smiles = dataframe[smiles_column].values
    except:
        print(dataframe)
    ##### The fp generator is different than the one in the Optimizer -- isn't used in the optimizer so its fine
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(fpSize=fp_length)
    mols = [Chem.MolFromSmiles(smi) for smi in smiles]
    # fps = [mfpgen.GetFingerprint(mol) for mol in mols]
    # bit_fps = [fp.ToBitString() for fp in fps]

    fps_array = np.array([mfpgen.GetFingerprintAsNumPy(mol) for mol in mols if mol is not None])

    return fps_array

def combine_into_fp_df(dataframe, smiles_column, target_name, fp_length, calc_smiles=True):
    ''' Combine some of the repeated methods of concatenating the dataframe with bit fingerprints into a single method '''
    fp_df = pd.DataFrame()
    if(calc_smiles == True):
        bit_fps = smiles_to_fp(dataframe, smiles_column, fp_length)
        for fin in list(bit_fps):
            fp_df = pd.concat([fp_df, string_to_dataframe_row(fin)])
        # dataframe['Fingerprints'] = bit_fps
    else:  
        for fin in list(dataframe['Fingerprints']):
            fp_df = pd.concat([fp_df, string_to_dataframe_row(fin)])

    fp_df = fp_df.apply(pd.to_numeric)
    fp_df[target_name] = dataframe[target_name].values
    fp_df['priceUsd'] = dataframe['priceUsd'].values
    fp_df[smiles_column] = dataframe[smiles_column].values
    fp_df['vendor'] = dataframe['vendor'].values
    fp_df['time_days'] = dataframe['time_days'].values
    fp_df.reset_index(drop=True, inplace=True)

    return fp_df

def sample_diversity_simulation(dataframe, smiles_column, seed, simulation_percent, updated_cost):
    '''
     Takes a chunk of the input data and simulates it as a diversity sample that is common for real runs and updates the cost to cheap
    '''
    diversity_sample = dataframe.sample(frac=simulation_percent, random_state=seed)
    diversity_sample['priceUsd'] = updated_cost

    ## Remove the sample from the dataframe
    #dataframe = pd.concat([dataframe, diversity_sample, diversity_sample]).drop_duplicates(subset=[smiles_column] ,keep=False)
    dataframe = dataframe.drop(diversity_sample.index)
    ## Add it back in
    dataframe = pd.concat([diversity_sample, dataframe]).reset_index(drop=True)

    return dataframe

def initialize_water_mol(dataframe, smiles_column, target_name, iteration, fp_length):
    ''' 
    Initialize the empty water mol that will be used to fill in space in the assay if less than 80 molecules
    ''' 
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(fpSize=fp_length)
    mols = Chem.MolFromSmiles('O')
    fps = mfpgen.GetFingerprint(mols)
    water_fps = fps.ToBitString()

    #water_fps = smiles_to_fp(water_mol, smiles_column, fp_length)
    water_fp_df = pd.DataFrame()
    water_fp_df = pd.concat([water_fp_df, string_to_dataframe_row(water_fps)])
    water_fp_df = water_fp_df.apply(pd.to_numeric)

    #water_mol = pd.DataFrame(columns=dataframe.columns)
    water_fp_df[smiles_column] = 'O'
    water_fp_df[target_name] = 0
    water_fp_df['priceUsd'] = 0
    water_fp_df['Iteration'] = iteration
    water_fp_df['vendor'] = 0
    water_fp_df['time_days'] = 0

    # water_fps = smiles_to_fp(water_mol, smiles_column, fp_length)
    # water_fp_df = pd.DataFrame()
    # water_fp_df = pd.concat([water_fp_df, string_to_dataframe_row(water_fps)])

    # water_fp_df = pd.DataFrame([list(water_fps)], columns=[f'pos_{i+1}' for i in range(len(water_fps))])

    # water_mol = pd.concat([water_fp_df, water_mol])


    return water_fp_df

def move_files(starting_directory, target_directory):
    '''
    Move all the files from the checkpointing directory into the resulting directory so we can keep the checkpointing data
    '''
    file_names = os.listdir(starting_directory)
        
    for file_name in file_names:
        shutil.move(os.path.join(starting_directory, file_name), target_directory)

def get_train_target(train_df, encoding_length, target_name='Keck_Pria_AS_Retest'):
    # Get the fingerprint rows and target as separate dfs
    feature_columns = [f'pos_{i+1}' for i in range(encoding_length)]
    train_x = pd.DataFrame(train_df[feature_columns].values, columns=feature_columns)
    train_y = np.array(train_df[target_name])
    
    return train_x, train_y

def limit_cost_by_budget(dataframe, budget):
    '''
    Trims down the dataframe if the total cost of the chosen molecules is greater than the budget
    '''
    total_cost = 0
    trimmed_rows = []
    trimmed_df = pd.DataFrame()

    for index, row in dataframe.iterrows():
        total_cost += row['priceUsd']
        if(total_cost > budget):
            #trimmed_df = pd.concat(trimmed_rows, ignore_index=True)
            #print('Trimmed Rows: %s'%( trimmed_df))
            return trimmed_df
        else:
            trimmed_df = pd.concat([trimmed_df, row.to_frame().T], ignore_index=True)
            #trimmed_rows.append(row)

        #print('Total Cost: %s'%(total_cost))
    ## Combining all the rows that were under budget 
    #print('Trimmed Rows: %s'%( trimmed_rows))
    trimmed_df = pd.concat(trimmed_rows, ignore_index=True)
    # if(len(trimmed_df) < plate_size):
    #     water_df = pd.concat([water_mol]*(plate_size-len(trimmed_df)), ignore_index=True)
    #     trimmed_df = pd.concat([trimmed_df, water_df])

    return trimmed_df




def get_samples(dataframe, samples, seed):
    # Sample points and return samples and dataframe without samples
    sampled_df = dataframe.sample(n=samples, random_state=seed)
    # Remove the samples and shuffle the dataframe
    dataframe = dataframe.drop(sampled_df.index)
    dataframe = dataframe.sample(frac=1).reset_index(drop=True)

    return dataframe, sampled_df

def get_random_selection(dataframe, samples, target_name, seed):
    '''Start the random selection'''
    random_selection_set = dataframe.sample(n=samples, random_state=seed)
    random_selection_set.dropna(subset=['priceUsd', target_name], inplace=True)
    if(len(random_selection_set) != samples):
        while(len(random_selection_set) != samples):
            new_samples_needed = samples - len(random_selection_set)
            temp_selection = dataframe.sample(n=new_samples_needed, random_state=seed)
            temp_selection.dropna(subset=['priceUsd', target_name], inplace=True)
            random_selection_set = pd.concat([random_selection_set, temp_selection])
            
        return random_selection_set
    else:
        return random_selection_set

def randomly_select_by_cost(dataframe, budget, seed):
    '''Gets the random selection set where the cost is < budget ''' 
    selection_df = pd.DataFrame()
    current_cost = 0
    temp_df = dataframe.copy()

    while(current_cost < budget):
        if(len(temp_df) == 0 or len(selection_df) == len(temp_df)):
            break
        selected_row = temp_df.sample(n=1, random_state=seed)
        if((selected_row['priceUsd'].values[0] + current_cost) > budget):
            break
        
        current_cost += selected_row['priceUsd'].values[0]
        selection_df = pd.concat([selection_df, selected_row])

        temp_df.drop(selected_row.index, inplace=True)

    return selection_df

def tanimoto_dissimilarity(X, Y, X_batch_size=50, Y_batch_size=50):
    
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

def calculate_diversity(X, Y):
    ''' Calculate the diversity of a point relative to the rest of observed points -- helper function to the eval_function_w_diversity'''
    dissimilarity = tanimoto_dissimilarity(X, Y).reshape(1, len(Y))
    
    return np.average(dissimilarity)

def get_diversity(dataframe, fp_length=1024):
    ''' Get diversity metrics for random selection set'''
    diversities = []

    all_fps = dataframe[[f'pos_{i+1}' for i in range(fp_length)]].values

    for i in range(len(all_fps)):
        X = all_fps[i:i+1]
        Y = np.delete(all_fps, i, axis=0)

        diversities.append(calculate_diversity(X,Y))

    return diversities

# def get_diversity(dataframe, smiles_column):
#     '''Get the diversity metrics for random selection set. '''
#     fpgen = AllChem.GetRDKitFPGenerator(fpSize=1024)
#     mols = [Chem.MolFromSmiles(smi) for smi in dataframe[smiles_column].values]
#     fps = [fpgen.GetFingerprint(mol) for mol in mols]
#     diversities = []
#     for i in range(len(fps)):
#         temp_diversity = []
#         for j in range(len(fps)):
#             if(i != j):
#                 temp_diversity.append(1 - DataStructs.TanimotoSimilarity(fps[i], fps[j]))
#         diversities.append(np.average(temp_diversity)) ## 1 - sim for diversity
        
#     return diversities

def count_retrieved(dataframe, target_name):
    pos_retrieved = []
    # print('Iteration Error: %s'%(int(max(dataframe['Iteration']))))
    # print('DataFrame Error: %s'%(dataframe))
    # print('Dataframe column: %s'%(type(dataframe['Iteration'])))
    for i in range(int(max(dataframe['Iteration']) + 1)):
        sorted_df = dataframe[dataframe['Iteration'] == i]
        pos_retrieved.append(sum(sorted_df[target_name]))

    return pos_retrieved

def count_total_retrieved(dataframe, target_name):
    pos_retrieved = []
    # print('Iteration Error: %s'%(int(max(dataframe['Iteration']))))
    # print('DataFrame Error: %s'%(dataframe))
    # print('Dataframe column: %s'%(type(dataframe['Iteration'])))
    for i in range(int(max(dataframe['Iteration']) + 1)):
        sorted_df = dataframe[dataframe['Iteration'] <= i]
        pos_retrieved.append(sorted_df[target_name].cumsum().max())

    return pos_retrieved

def str_to_bool(s):
    return s.strip().lower() == 'true'

def standardize(smiles: str, stereo=False, canon_tautomer=True) -> str:
    """Standardizing SMILES Using RDKit.

    Following: 
    1. https://bitsilla.com/blog/2021/06/standardizing-a-molecule-using-rdkit/
    2. https://github.com/greglandrum/RSC_OpenScience_Standardization_202104/blob/main/MolStandardize%20pieces.ipynb
    3. https://www.youtube.com/watch?v=eWTApNX8dJQ
    4. https://www.blopig.com/blog/2022/05/molecular-standardization/

    :param smiles: SMILES string.
    :param stereo: If True, keep stereochemistry information.
    :param canon_tautomer: If True, canonicalize tautomer.
    :returns: Standardized SMILES string.
    """
    try:
        mol = Chem.MolFromSmiles(smiles)

        # rdMolStandardize.Cleanup(mol) is equivalent to the molvs.Standardizer().standardize(mol) function
        # Remove H atoms, Sanitize, Disconnect metal bonds, Normalize, Reionize, Assign stereochemistry
        clean_mol = rdMolStandardize.Cleanup(mol)

        # Get the actual mol we are interested in (e.g., remove mixtures or salts, etc.)
        clean_mol = rdMolStandardize.FragmentParent(clean_mol)

        # Neutralize
        uncharger = rdMolStandardize.Uncharger()
        clean_mol = uncharger.uncharge(clean_mol)

        # Remove isotope
        for atom in clean_mol.GetAtoms():
            atom.SetIsotope(0)
    
        # Remove stereochemistry
        if not stereo:
            Chem.RemoveStereochemistry(clean_mol)

        # Get the canonical tautomer
        if canon_tautomer:
            te = rdMolStandardize.TautomerEnumerator()
            clean_mol = te.Canonicalize(clean_mol)

        return Chem.MolToSmiles(clean_mol), 0
    
    except Exception as e:
        print(f"{smiles}; {e}")
        # Return the original SMILES for further inspection or return None
        return smiles, 1


def canonicalize_smiles(dataframe, smiles_column):
    ''' Cannonicalize the SMILES string in the returned files so we can plot the unique actives per iteration '''
    if('Canon_SMILES' in dataframe.columns):
        return dataframe
    else:
        dataframe['Canon_SMILES'] = None
        for index, row in dataframe.iterrows():
            canon_smiles, fail = standardize(row[smiles_column])
            if(fail == 1):
                dataframe.at[row.name, 'Canon_SMILES'] = np.NaN
            else:
                dataframe.at[row.name, 'Canon_SMILES'] = canon_smiles

        return dataframe

def count_unique_retrieved(dataframe, smiles_column, target_name, iterations):
    ''' Count the unique actives retrieved using the canonical smiles'''
    unique_pos_retrieved = []
    total_unique_retrieved = []

    total_canon_dataframe = pd.DataFrame()

    ## Canonicalize the SMILES
    canon_dataframe = canonicalize_smiles(dataframe, smiles_column)

    for i in range(iterations):
        ## Grab by iteration
        iteration_df = canon_dataframe[canon_dataframe['Iteration'] == i]
        #print('Iteration DF: %s'%(iteration_df))
        ## Drop the non-canon smiles
        non_na_iteration_df = iteration_df.dropna(subset=['Canon_SMILES'])
        non_na_iteration_df.sort_values(by=[target_name], ascending=False, inplace=True)

        non_na_iteration_df.drop_duplicates(subset=['Canon_SMILES'], keep='first')

        unique_pos_retrieved.append(sum(non_na_iteration_df[target_name]))

        total_canon_dataframe = pd.concat([total_canon_dataframe, non_na_iteration_df])
        #print('Total Canon DF: %s'%(total_canon_dataframe))
        total_unique_retrieved.append(total_canon_dataframe[target_name].cumsum().max())


    return unique_pos_retrieved, total_unique_retrieved

def get_milestone_iterations(dataframe, cost_milestones):
    ''' Getting the iteration values for each of the cost milestones'''
    iteration_milestones = []
    for i in range(len(cost_milestones)):
        if(i != len(cost_milestones)-1):
            mask = dataframe['priceUsd'].cumsum() < int(cost_milestones[i + 1])
        else:
            mask = dataframe['priceUsd'].cumsum() <= int(cost_milestones[i])

        chosen = dataframe.loc[mask].copy()
        limited_df = dataframe.loc[dataframe.index.isin(chosen.index)]

        if(len(limited_df['Iteration']) == 0):
            iteration_milestones.append(np.nan)
        elif(max(limited_df['priceUsd'].cumsum().values) < int(cost_milestones[i])):
            iteration_milestones.append(np.nan)
        else:
            iteration_milestones.append(max(limited_df['Iteration']))

    return iteration_milestones

def add_stacked_vline_axes(ax, x, colors, total_width=0.0, clip_on=True, zorder=3, lw=6):
    """
    Draw stacked colored vertical segments at data x that span the visible axes height.
    Uses axes fraction coordinates for y so they always reach the top/bottom of the axes.
    total_width is ignored (axvline draws infinitesimal line). For a thicker column use lw.
    """
    n = len(colors)
    if n == 0:
        return
    # split [0,1] axes fraction into n segments
    for i, c in enumerate(colors):
        frac_y0 = i / n
        frac_y1 = (i + 1) / n
        # axvline uses ymin/ymax as fractions of axes height (0..1)
        ax.axvline(x=x, ymin=frac_y0, ymax=frac_y1,
                   color=c, linewidth=lw, zorder=zorder, clip_on=clip_on)

def plot_prices_with_milestones(cost_dict, milestone_dict, cost_milestones,
                                index_iterations, output_file, x_label, y_label, graph_type='Mean', figsize=(8,4)):

    markers = ['o', 'x', 's', 'P', '*', 'D', 'v', '.']
    colors = mpl.colormaps['tab10'].colors 
    max_len = max(len(v) for v in cost_dict.values())
    x_base = np.arange(1, max_len + 1)
    names = list(cost_dict.keys())
    n_series = len(names)

    # create output charts dir if needed
    out_dir = os.path.dirname(output_file)
    if out_dir:
        os.makedirs(out_dir + '/price_milestones', exist_ok=True)

    for k in range(len(cost_milestones)):
        output_file_name = f'{output_file}_{cost_milestones[k]}.png'
        cost_title = f'{graph_type} Prices with Milestones based on ${cost_milestones[k]}'

        fig, ax = plt.subplots(figsize=(12, 6))

        # Plot each series
        for j, name in enumerate(names):
            vals = cost_dict[name]
            # center groups on integer ticks (this produces fractional x positions)
            x = x_base[:len(vals)] + (j - (n_series-1)/2) * (0.8 / n_series)
            ax.plot(x, vals, marker=markers[j % len(markers)], color=colors[j % len(colors)], label=name, linewidth=2)

        # build mapping x -> list of colors to stack
        x_to_colors = {}
        for j, name in enumerate(names):
            vertical_val = milestone_dict.get(name, [None]*len(cost_milestones))[k]
            # skip invalid values (None, nan). tweak condition as needed
            if vertical_val is None or (isinstance(vertical_val, float) and math.isnan(vertical_val)):
                continue
            try:
                xv = float(vertical_val)
            except Exception:
                continue
            # optionally ignore non-positive / out-of-range milestones:
            # if xv <= 0: continue

            col = colors[j % len(colors)]
            x_to_colors.setdefault(xv, []).append(col)

        # ensure y-limits include some margin so stacks draw nicely
        ax.relim()
        ax.autoscale_view()

        # draw stacked vlines for each distinct x
        for xv, cols in x_to_colors.items():
            add_stacked_vline_axes(ax, xv, cols, lw=3, zorder=3)

        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_title(cost_title)
        ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
        ax.set_xticks(np.arange(1, max_len+1))
        plt.xticks(rotation = 90)
        plt.tight_layout()
        plt.savefig(out_dir + '/price_milestones/' + os.path.basename(output_file_name))
        plt.close(fig)

# def plot_prices_with_milestones(cost_dict, milestone_dict, cost_milestones, index_iterations, output_file, x_label, y_label, graph_type='Mean'):
#     ''' Plotting the costs with the iterations the models cross the defined cost milestones '''
#     markers = ['o', 'x', 's', 'P', '*', 'D', 'v', '.']
#     colors = mpl.colormaps['Dark2'].colors 
#     max_len = max(len(v) for v in cost_dict.values())
#     x_base = np.arange(1, max_len + 1)
#     names = list(cost_dict.keys())
#     n_series = len(names)
#     width = 0.8 / n_series   # total bar width 0.8 split among series
#     fig, ax = plt.subplots(figsize=(8, 4))
#     ## Plotting each values
#     for k in range(len(cost_milestones)):
#         output_file_name = '%s_%s.png'%(output_file, cost_milestones[k])
#         cost_title = '%s Prices with Milestones based on $%s'%(graph_type, cost_milestones[k])
#         cost_iteration_milestones = []
#         colors_used = []
#         i = 0
#         for j, name in enumerate(names):
#             vals = cost_dict[name]
#             x = x_base[:len(vals)] + (j - (n_series-1)/2) * width   # center groups on integer ticks
#             ax.plot(x, vals, marker=markers[i], color=colors[i], label=name)
#             #i += 1 
#             ## Vertical Line
#             vertical_val = milestone_dict[name][k]
#             cost_iteration_milestones.append(vertical_val)
#             colors_used.append(colors[i])
#             #plt.axvline(vertical_val, color=colors[i])
#             i += 1

#         add_stacked_vline(ax, cost_iteration_milestones, colors_used, ymin=None, ymax=None, pad=0.0, lw=4, zorder=2)
#         plt.xlabel(x_label)
#         plt.ylabel(y_label)
#         plt.title(cost_title)
#         ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
#         plt.tight_layout()
#         plt.savefig(output_file_name)
#         #plt.show()
#         plt.close()


def plot_values(value_dict, output_file, index_iterations, x_label, y_label, title=None, graph_type='bar'):
    ''' Plotting all the dictionary values from the runs'''
    markers = ['o', 'x', 's', 'P', '*', 'D', 'v', '.', '2', 'p', 'h', '8']
    colors = mpl.colormaps['tab10'].colors 
    max_len = max(len(v) for v in value_dict.values())
    x_base = np.arange(1, max_len + 1)
    names = list(value_dict.keys())
    n_series = len(names)
    width = 0.8 / n_series   # total bar width 0.8 split among series
    plt.figure(figsize=(8, 4))
    if(graph_type == 'bar'):
        for i, name in enumerate(names):
            vals = value_dict[name]
            x = x_base[:len(vals)] + (i - (n_series-1)/2) * width   # center groups on integer ticks
            plt.bar(x, vals, width=width, color=colors[i], label=name)
    elif(graph_type == 'line'):
        i = 0
        for i, name in enumerate(names):
            vals = value_dict[name]
            x = x_base[:len(vals)] + (i - (n_series-1)/2) * width   # center groups on integer ticks
            plt.plot(x, vals, marker=markers[i], color=colors[i], label=name)
            i += 1 
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    if(title != None):
        plt.title(title)
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    plt.tight_layout()
    plt.savefig(output_file)
    #plt.show()
    plt.close()

def plot_values_with_error(value_dict, mean_bars, error_bars, output_file, index_iterations, x_label, y_label, title=None, graph_type='bar'):
    ''' Plotting all the dictionary values from the runs'''
    markers = ['o', 'x', 's', 'P', '*', 'D', 'v', '.', '2', 'p', 'h', '8']
    colors = mpl.colormaps['tab10'].colors 
    max_len = max(len(v) for v in value_dict.values())
    x_base = np.arange(1, max_len + 1)
    names = list(value_dict.keys())
    n_series = len(names)
    width = 0.8 / n_series   # total bar width 0.8 split among series
    plt.figure(figsize=(16, 8))
    if(graph_type == 'bar'):
        for i, name in enumerate(names):
            try:
                vals = value_dict[name]
                vals = mean_bars[name]
                x = x_base[:len(vals)] + (i - (n_series-1)/2) * width   # center groups on integer ticks
                plt.bar(x, vals, width=width, color=colors[i], label=name)
                mask = ~np.isnan(mean_bars[name])
                # print('Name: %s'%(name))
                # print(mean_bars[name][:len(x)])
                # print(error_bars[name])
                # print()
                plt.errorbar(x[:len(mean_bars[name][mask])], mean_bars[name][mask], yerr=error_bars[name][mask], color='black', linestyle='none', marker='o')
            except:
                continue

    elif(graph_type == 'line'):
        i = 0
        for i, name in enumerate(names):
            try:
                vals = value_dict[name]
                vals = mean_bars[name]
                x = x_base[:len(vals)] + (i - (n_series-1)/2) * width   # center groups on integer ticks
                plt.plot(x, vals, marker=markers[i], color=colors[i], label=name)
                plt.errorbar(x, mean_bars[name], yerr=error_bars[name], color='black', linestyle='none', marker='o')
                i += 1 
            except:
                i+=1
                continue
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    if(title != None):
        plt.title(title)
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    plt.tight_layout()
    plt.savefig(output_file)
    #plt.show()
    plt.close()

# def plot_retrieved(directory, pos_retrieved, iterations, stage2):
#     ## Convert all to int as the checkpointing function converts it to string
#     pos_retrieved = [list(map(int, x)) for x in pos_retrieved]
#     ## Change the way pos_retreived is read so it can handle different lengths
#     if(stage2 == 'bandit'):
#         pos_retrieved_bandit = [x for _,_,_,_,_,_,x in pos_retrieved] 
#     elif(stage2 == 'knapsack'):
#         pos_retrieved_rand_knap = [x for _,_,x,_,_,_,_ in pos_retrieved]
#         pos_retrieved_rand_knap_no_div = [x for _,_,_,x,_,_,_ in pos_retrieved]
#         pos_retrieved_optim = [x for _,_,_,_,x,_,_ in pos_retrieved]
#         pos_retrieved_optim_no_div = [x for _,_,_,_,_,x,_ in pos_retrieved]
#     elif(stage2 == 'random'):
#         pos_retrieved_double_rand = [x for x,_,_,_,_,_,_ in pos_retrieved]
#         pos_retrieved_bo_rand = [x for _,x,_,_,_,_,_ in pos_retrieved]
#     else:
#         print('A known selection for the Stage 2 filtering is needed. ')

#     data = {'Random + Random': pos_retrieved_double_rand, 'BO + Random': pos_retrieved_bo_rand,
#         'Random + Knapsack': pos_retrieved_rand_knap, 'Random + Knapsack (No Diversity)': pos_retrieved_rand_knap_no_div,
#             'BO + Knapsack': pos_retrieved_optim, 'BO + Knapsack (No Diversity)': pos_retrieved_optim_no_div,
#             'BO + Bandit': pos_retrieved_bandit}
#     index_iterations = [str(i) for i in range(iterations)]
#     plotting_df = pd.DataFrame(data, columns=list(data.keys()), index=index_iterations)
#     plotting_df.plot.barh()
#     plt.ylabel('Iterations')
#     plt.xlabel('Number of Actives Retrieved')
#     plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
#     plt.tight_layout()
#     plt.savefig(directory + 'positive_retrieved_per_iteration.png')
#     plt.close()

def parse_checkpoint_uncertainties(uncertainties, bo_points, iteration):
    ''' Get a list of uncertainties from the checkpoints based on the iterations '''
    total_uncertainties = []
    for i in range(iteration):
        total_uncertainties.append(uncertainties[:bo_points])
        del uncertainties[:bo_points]
    
    return total_uncertainties


def get_iteration_uncertainties(total_uncertainties_df, iterations):
    ''' Take the total uncertainties/chosen points and retrieve the mean and max values for each iteration '''
    mean_uncertainties = []
    max_uncertainties = []
    for i in range(iterations):

        uncertainty_df = total_uncertainties_df[total_uncertainties_df['Iteration'] == i]

        mean_uncertainties.append(uncertainty_df['Uncertainties'].sum() / len(uncertainty_df))
        max_uncertainties.append(max(uncertainty_df['Uncertainties']))

    return mean_uncertainties, max_uncertainties

# def get_iteration_uncertainties(total_uncertainties, total_results, iterations):
#     ''' Take the total uncertainties/chosen points and retrieve the mean and max values for each iteration '''
#     mean_uncertainties = []
#     max_uncertainties = []
#     for i in range(len(total_uncertainties)):

#         mean_uncertainties.append(sum(total_uncertainties[i])/ len(total_uncertainties[i]))
#         max_uncertainties.append(max(total_uncertainties[i]))
    
#     mean_activities = []
#     max_activities = []
#     for i in range(iterations):
#         mean_activities.append(total_results[total_results['Iteration'] == i]['Activity_Uncertainty'].mean())
#         max_activities.append(total_results[total_results['Iteration'] == i]['Activity_Uncertainty'].max())

#     return mean_uncertainties, max_uncertainties, mean_activities, max_activities

def get_iteration_prices(results, iterations):
    ''' Get the pricing information for each of the results per iteration'''
    mean_prices = []
    max_prices = []
    non_zero_results = results[results['priceUsd'] != 0]
    for i in range(int(iterations)):
        iteration_df = non_zero_results[non_zero_results['Iteration'] == i]
        # print('Iteration DF: %s'%(iteration_df))
        # print('Mean Price/Iteration: %s/%s'%(iteration_df['priceUsd'].mean(), i))
        # print('Max Price/Iteration: %s/%s'%(max(iteration_df['priceUsd']), i))
        mean_prices.append(non_zero_results[non_zero_results['Iteration'] == i]['priceUsd'].mean())
        max_prices.append(non_zero_results[non_zero_results['Iteration'] == i]['priceUsd'].max())

    return mean_prices, max_prices

# Validation experiment:
def validate_prefiltering_loss(optimizer, n_test=1000):
    """
    Measure how many top GP candidates are lost to RF filtering.
    """
    # Get all candidates
    candidate_X = optimizer.candidate_df[optimizer.feature_columns].values
    
    print('Validating RF scores. ')
    # Score with RF (fast)
    rf_scores = optimizer.rf.predict_proba(candidate_X)[:, 1]

    print('Validating NN scores. ')
    nn_start_time = time.time()
    nn_scores = optimizer.predict_with_nn(np.arange(len(optimizer.candidate_df)))
    print('NN Scoring Time: %s'%(time.time() - nn_start_time))
    print()
    
    print('Fitting the GP for validation. ')
    # Score with GP (slow, but do it once for validation)
    optimizer.fit_gp()
    gp_means, gp_stds = optimizer.get_posterior_stats(candidate_X)
    gp_acquisition = gp_means + 2.0 * gp_stds  # UCB
    
    # Get top candidates by each methods
    top_gp_indices = np.argsort(gp_acquisition)[-n_test:]

    ratios = [0.02, 0.05, 0.1, 0.2, 0.5]

    recall_rf, recall_nn = [], []

    for ratio in ratios:
        n_keep = int(n_test / ratio)  # This is where the *10, *5, etc. comes from
        top_rf_indices = np.argsort(rf_scores)[-n_keep:]
        top_nn_indices = np.argsort(nn_scores)[-n_keep:]
        
        overlap = len(np.intersect1d(top_gp_indices, top_rf_indices))
        recall = overlap / n_test
        recall_rf.append(recall)

        overlap_nn = len(np.intersect1d(top_gp_indices, top_nn_indices))
        recall_n = overlap_nn / n_test
        recall_nn.append(recall_n)
        
        print(f"Keep top {ratio*100:.0f}% ({n_keep:,} molecules):")
        print(f"  Recall RF: {recall:.1%} ({overlap}/{n_test} of GP's best retained)")
        print(f"  Lost RF: {n_test - overlap} potentially good molecules")
        print(f"  Recall NN: {recall_n:.1%} ({overlap_nn}/{n_test} of GP's best retained)")
        print(f"  Lost NN: {n_test - overlap_nn} potentially good molecules")
        print(f"  Speedup: {len(candidate_X)/n_keep:.1f}x")
        print()
    
    # top_rf_indices = np.argsort(rf_scores)[-n_test*10:]  # 10x more for RF
    # top_nn_indices = np.argsort(nn_scores)[-n_test*10:]
    
    # Calculate overlap
    # overlap_rf = len(np.intersect1d(top_gp_indices, top_rf_indices))
    # recall_rf = overlap_rf / n_test

    
    # print(f"RF-GP Correlation: {np.corrcoef(rf_scores, gp_acquisition)[0,1]:.3f}")
    # print(f"Top-{n_test} Recall: {recall_rf:.1%}")
    # print(f"Lost {n_test - overlap_rf} potentially good molecules")

    # print(f"NN-GP Correlation: {np.corrcoef(nn_scores, gp_acquisition)[0,1]:.3f}")
    # print(f"Top-{n_test} Recall: {recall_nn:.1%}")
    # print(f"Lost {n_test - overlap_nn} potentially good molecules")
    
    return recall_rf, recall_nn