import numpy as np
import pandas as pd
import random
from joblib import dump, load
import math
from numpy.random import choice
from collections import Counter, defaultdict

class MultiArmedBandit:
    def __init__(self,
                candidate_df: pd.DataFrame,
                clusters: int,
                budget: int,
                plate_size : int,
                seed : int,
                batch_draw=True,
                batch_size=None, ## Defaults to None and will be the plate size
                cluster_column: str = 'Cluster',
                activity_column: str = 'Activity_Uncertainty', 
                gamma: float = 0.5,
                fp_length: int = None):
        ''' 
        Initialize the MultiArmedBandit:

        - candidate_df: The dataframe of the resulting data after Bayesian Optimizer
        - clusters: The total number of clusters initialized at the start of the runtime of the code
        - budget: The budget that will dictate when the bandit should stop
        - cluster_column: The column that indicates what cluster a point belongs to
        - activity_column: The column that indicates the reward (in our case the activity_uncertainty calculation from the Bayesian Optimizer)
        - gamma: The float that helps scale the bandit (still need to figure out how to initialize it)
        '''
        self.candidate_df = candidate_df
        self.cluster_column = cluster_column
        self.activity_column = activity_column
        #self.total_clusters = clusters
        ## An exhausted pool is saved as an empty candidate_df, so load_model() must be able
        ## to rebuild from it; max() on an empty list previously raised here. update_dataframe()
        ## repopulates the pool immediately after a reload, so an empty start is safe.
        if len(self.candidate_df) > 0:
            self.num_chosen_clusters = len(np.unique(self.candidate_df[self.cluster_column]))
            self.clusters_present = list(np.unique(self.candidate_df[self.cluster_column]))
            self.total_clusters = max(self.clusters_present)
        else:
            self.num_chosen_clusters = 0
            self.clusters_present = []
            self.total_clusters = clusters if clusters else 0
        self.budget = budget
        self.seed = seed
        ## Encode this in the init
        ## Was hardcoded to 1024, which raised KeyError on any run with --fp_length != 1024.
        ## Prefer the explicit fp_length, else infer from the candidate columns present.
        if fp_length is not None:
            self.feature_columns = [f'pos_{i+1}' for i in range(fp_length)]
        else:
            present = [c for c in self.candidate_df.columns if c.startswith('pos_')]
            self.feature_columns = (sorted(present, key=lambda c: int(c.split('_')[1]))
                                    if present else [f'pos_{i+1}' for i in range(1024)])

        self.plate_size = plate_size
        self.batch_draw = batch_draw ### Modify to be in the class init
        self.batch_size = batch_size
        if(self.batch_size == None):
            self.batch_size = self.plate_size
        elif(self.batch_size == None and len(candidate_df) > 0):
            self.batch_size = min(self.plate_size, len(candidate_df))
        
        #print('Bandit Candidate Dataframe: %s'%(self.candidate_df))
        #print('Bandit Candidate Costs: %s'%(self.candidate_df['priceUsd']))
        if(len(self.candidate_df) > 0):
            self.candidate_df['Cost'] = self.candidate_df['priceUsd'] / max(self.candidate_df['priceUsd'])
            self.candidate_df['Cluster Diversity'] = 0.0
        #print('Bandit Candidate Columns: %s'%(self.candidate_df.columns))

        self.gamma = gamma
        self.nu = (1 - 1e-9) ### Not within initial formulation but allows for some leneincy with updating v
        # self.weights = [0 for i in range(self.total_clusters + 1)] ## Updated to 1 in run_bandit for clusters present
        # self.cum_weights = self.weights
        self.weights = defaultdict(float)
        self.cum_weights = defaultdict(float)
        self.v = 1
        self.set_S = []
        self.probabilities = {}
        # self.rewards = [0 for i in range(self.total_clusters + 1)]
        # self.costs = [0 for i in range(self.total_clusters + 1)]
        # self.rewards = {i:0 for i in range(self.total_clusters + 1)}
        # self.costs = {i:0 for i in range(self.total_clusters + 1)}
        # self.arm_costs = {i:0 for i in range(self.total_clusters + 1)}
        self.rewards = defaultdict(float)
        self.costs = defaultdict(float)
        self.arm_costs = defaultdict(float)

        self.arms_drawn = []
        # self.arm_costs = [0]*self.total_clusters
        self.iteration_actions = pd.DataFrame(columns=self.candidate_df.columns)
        self.total_actions = []

        self.total_gains = [] ### Append each iteration's gains/losses to the list to keep track of per iteration metrics
        self.total_losses = []
        self.iteration_cost = 0
        self.gains = 0
        self.losses = 0
        ## Update weights to be 1 for clusters that are present
        for i in self.clusters_present:
            self.weights[i] = 1

        
    def save_model(self, filepath, compress: int = 3):
        ''' Saves MAB state to be reloaded during checkpointing. '''
        # print('Pre-State Candidate Dataframe: %s'%(self.candidate_df))
        # print('Pre-State Columns: %s'%(self.candidate_df.columns))
        state = {
            'candidate_df' : self.candidate_df.copy(deep=True),
            'cluster_column' : self.cluster_column,
            'activity_column' : self.activity_column,
            'total_clusters' : self.total_clusters,
            'budget' : self.budget,
            'plate_size' : self.plate_size,
            'seed' : self.seed,
            'gamma' : self.gamma,
            'weights' : self.weights,
            'v' : self.v,
            'probabilities' : self.probabilities,
            'rewards' : self.rewards,
            'costs' : self.costs,
            'total_actions' : self.total_actions,
            'total_gains' : self.total_gains,
            'total_losses' : self.total_losses,
            'cum_weights' : self.cum_weights    
        }

        # Save with joblib
        dump(state, filepath, compress=compress)

    @classmethod
    def load_model(cls, filepath) -> 'MultiArmedBandit':
        ''' Load the MAB after checkpointing has been resumed. '''

        state = load(filepath)

        #print('State Candidate Dataframe: %s'%(state['candidate_df']))

        ## Reinitalize the saved state as a new instance 
        mab = cls(
            candidate_df = state['candidate_df'],
            clusters = state['total_clusters'],
            budget = state['budget'],
            plate_size = state['plate_size'],
            seed = state['seed'],
            cluster_column = state['cluster_column'],
            activity_column = state['activity_column'],
            gamma = state['gamma']
        )

        mab.weights = state['weights']
        mab.v = state['v']
        mab.probabilities = state['probabilities']
        mab.rewards = state['rewards']
        mab.costs = state['costs']
        mab.total_actions = state['total_actions']
        mab.total_gains = state['total_gains']
        mab.total_losses = state['total_losses']
        mab.cum_weights = state['cum_weights']

        return mab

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

    def calculate_cluster_diversity(self):
        ''' Calculate the cluster diversity for each cluster '''
        for cluster in self.clusters_present:

            cluster_candidate_df = self.candidate_df[self.candidate_df[self.cluster_column] == cluster]

            for index, row in cluster_candidate_df.iterrows():
                dissimilarity = self.tanimoto_dissimilarity(row[self.feature_columns].values, 
                                        cluster_candidate_df[self.feature_columns].values).reshape(1, cluster_candidate_df.shape[0])

                self.candidate_df.at[row.name, 'Cluster Diversity'] = np.average(dissimilarity)

    def check_if(self):
        ''' Check the if statement in the pseudo code in the Bandit to determine if v_t should be calculated '''
        #sum_w = sum(self.weights) / (1 - self.gamma)
        sum_w = sum(self.weights.values()) / (1 - self.gamma)

        #maxes = np.argwhere(self.weights == np.amax(self.weights)).flatten().tolist()
        weight_values = np.array(list(self.weights.values()))
        weight_keys = np.array(list(self.weights.keys()))
        maxes = weight_keys[weight_values == np.amax(weight_values)].tolist()
        #print('ArgMax: %s'%(max(maxes)))
    
        return max(maxes) >= (((1/self.num_chosen_clusters) - (self.gamma/self.total_clusters)) * sum_w)

    def get_set(self):
        ''' Get the set S(t) where w(t) > v(t)'''
        # for i in range(len(self.weights)):
        for i in self.weights:
            if(self.weights[i] >= (self.nu * self.v)):
                self.set_S.append(i)
        
        return self.set_S

    def calculate_probabilities(self):
        ''' Calculate the probabilities for arms '''
        #This will do clusters based on index, not on clusters assigned
        #for i in self.clusters_present:
        # for i in range(len(self.weights)):
        for i in self.weights:
            if(i in self.clusters_present):
                # self.probabilities[i] = self.num_chosen_clusters * ((1 - self.gamma) * (self.weights[i] / sum(self.weights))  
                #                                                 + (self.gamma/self.total_clusters))
                self.probabilities[i] = self.num_chosen_clusters * ((1 - self.gamma) * (self.weights[i] / sum(self.weights.values()))  
                                                                + (self.gamma/self.total_clusters))
            else:
                self.probabilities[i] = 0

    def draw_arm(self, batch_size=1):
        ''' Draws an arm based on the probability distribution '''
        #arm = choice(list(self.probabilities.keys()), size=batch_size, p=list(self.probabilities.values()), replace=True)
        random.seed(self.seed)
        arm = random.choices(list(self.probabilities.keys()), list(self.probabilities.values()), k=batch_size)
        print('Arms Drawn: %s / %s '%(arm, len(arm)))
        print('---------------------- \n')
        return arm

    def draw_extra_arm(self, batch_size=1):
        ''' Draws an extra arm based on updated candidate dataframe '''
        random.seed(self.seed)
        temp_probabilities = self.probabilities.copy()
        updated_clusters_present = list(np.unique(self.candidate_df[self.cluster_column]))

        for key in temp_probabilities.keys():
            if(key not in updated_clusters_present):
                temp_probabilities[key] = 0

        if(sum(temp_probabilities.values()) == 0):
            return [None]

        arm = random.choices(list(temp_probabilities.keys()), list(temp_probabilities.values()), k=batch_size)
        #print('Arms Drawn: %s / %s '%(arm, len(arm)))
        #print('---------------------- \n')
        return arm

    def select_actions(self, current_iteration):
        ''' Selects action and updates based on if its batched or singular update '''
        #print(f'DEBUG: plate_size = {self.plate_size}, batch_size = {self.batch_size}')

        if(self.batch_draw == True):
            ## Initialize the action/cost lists for updating the weights post-draw
            iteration_rows = []
            ## Draw the arms
            clusters_chosen = self.draw_arm(batch_size=self.batch_size)
            self.arms_drawn = clusters_chosen

            for cluster in clusters_chosen:
        
                if(len(self.candidate_df) == 0):
                    print('Candidate DF is empty.')
                    break
                if(len(iteration_rows) >= self.plate_size):
                    print('Reached plate size. ')
                    break
                #print('Lengths of Bandit Candidate Dataframe: %s'%(len(self.candidate_df)))
                action_cost, mol_cost, action_reward, action_row = self.get_action(cluster)

                if(len(action_row) == 0 or action_cost == 0):
                    print('No valid molecules found in Cluster %s. '%(cluster))
                    continue

                ## Update the arms cost
                self.arm_costs[cluster] +=  abs(action_cost / self.probabilities[cluster])
                self.losses += mol_cost
                ## Update the rewards after screening

                ## Update actions
                self.total_actions.append((current_iteration, cluster, action_reward, mol_cost))
                iteration_rows.append(action_row)
            
            self.iteration_actions = pd.concat(iteration_rows, ignore_index=True)
            self.total_losses.append(self.losses)

            # I don't think I need the return 
            #return self.iteration_actions
        # ''' 
        # I'm not confident I can do single batch sizes because I need the true values to update weights and probabilities
        
        # If using the single choice updates, then unsure how accurate the model will be because it will initially choose based on 
        # predicted reward, and then update all the arms after finding the true values
        # '''
        else:
            ## Initialize the iteration rows
            iteration_rows = []
            ## Reset the arms_drawn -- unsure 
            self.arms_drawn = []

            for i in range(self.plate_size):
                ## Choose cluster
                clusters_chosen = self.draw_arm(batch_size=1)[0]
                self.arms_drawn.append(clusters_chosen)
                ## Get the costs/row from chosen cluster
                action_cost, mol_cost, action_reward, action_row = self.get_action(clusters_chosen)
                
                self.rewards[clusters_chosen] = abs(action_reward / self.probabilities[clusters_chosen])
                self.costs[clusters_chosen] = abs(action_cost / self.probabilities[clusters_chosen])
                self.arm_costs[clusters_chosen] +=  abs(action_cost / self.probabilities[clusters_chosen])

                self.gains += action_reward
                self.losses += mol_cost
                
                self.iteration_cost += mol_cost
                self.total_actions.append((current_iteration, clusters_chosen, action_reward, mol_cost))
                ## Update v
                self.check_and_update()
                ## Update the weights and probabilities
                exponent = ((self.num_chosen_clusters * self.gamma) / self.total_clusters) \
                                                        * ((self.rewards[clusters_chosen] - self.costs[clusters_chosen])) 
                                                        #* self.set_identity_function(sorted_probabilities[i][0])) 
                print('Cluster: %s'%(clusters_chosen))
                print('Weights: %s'%(self.weights[clusters_chosen]))
                print('Exponent: %s'%(exponent))
                print('Weights to Exp: %s' %(self.weights[clusters_chosen] * math.exp(exponent)))
                ## Update the weight
                self.weights[clusters_chosen] = self.weights[clusters_chosen] * math.exp(exponent)

                print('Updated Weights: %s'%(self.weights[clusters_chosen]))
                ## Update probability for that cluster
                # self.probabilities[clusters_chosen] = self.num_chosen_clusters \
                #                                 * ((1 - self.gamma) * (self.weights[clusters_chosen] / sum(self.weights)) \
                #                                 + (self.gamma/self.total_clusters))
                self.probabilities[clusters_chosen] = self.num_chosen_clusters \
                                                * ((1 - self.gamma) * (self.weights[clusters_chosen] / sum(self.weights.values())) \
                                                + (self.gamma/self.total_clusters))

                ## Update the iteration_rows
                iteration_rows.append(action_row)
            
            ## Update actions for iterations
            self.iteration_actions = pd.concat(iteration_rows, ignore_index=True)
            self.total_gains.append(self.gains)
            self.total_losses.append(self.losses)


    def update_bandit(self, update_frame, true_column):
        '''
        Update the bandit arms after each iteration after learning the true values of activity from the screening

        Ideally the update_frame will be the same dataframe as the one returned from the previous method, but with the true_column
        added. I will update the bandit eventually to keep track of the actions chosen that will include the SMILES strings so 
        we can just update the bandit with the SMILES strings and true values.
        ''' 

        clusters_chosen_dict = Counter(self.arms_drawn)
        total_cost_per_arm = defaultdict(float)
        true_reward_per_arm = defaultdict(float)
        # self.arm_costs[cluster] is the action cost per arm

        ## Aggegrating the average cost per arm and the average reward per arm 
        ''' Unsure if this is the best way to do this, but it should work in the interim -- with averaging everything'''
        for cluster in np.unique(list(clusters_chosen_dict.keys())):

            chosen_cluster_df = self.iteration_actions[self.iteration_actions[self.cluster_column] == cluster]

            ## Taking the average per arm
            total_cost_per_arm[cluster] = sum(chosen_cluster_df['priceUsd']) / clusters_chosen_dict[cluster]
            true_reward_per_arm[cluster] = sum(chosen_cluster_df[true_column]) / clusters_chosen_dict[cluster]
            #true_reward_per_arm[cluster] = max(chosen_cluster_df[true_column])
            self.arm_costs[cluster] = self.arm_costs[cluster] / clusters_chosen_dict[cluster]

            ## Updating the weights and probabilities
            exponent = ((self.num_chosen_clusters * self.gamma) / self.total_clusters) \
                                                    * ((true_reward_per_arm[cluster] - self.arm_costs[cluster])) 
                                                    #* self.set_identity_function(sorted_probabilities[i][0])) 
            #print('Cluster: %s'%(cluster))
            #print('Weights: %s'%(cluster))
            #print('Exponent: %s'%(exponent))
            #print('Weights to Exp: %s' %(self.weights[cluster] * math.exp(exponent)))
            ## Update the weight
            self.weights[cluster] = self.weights[cluster] * math.exp(exponent)

            #print('Updated Weights: %s'%(self.weights[cluster]))
            ## Update probability for that cluster
            # self.probabilities[cluster] = self.num_chosen_clusters \
            #                                 * ((1 - self.gamma) * (self.weights[cluster] / sum(self.weights)) \
            #                                 + (self.gamma/self.total_clusters))
            self.probabilities[cluster] = self.num_chosen_clusters \
                                            * ((1 - self.gamma) * (self.weights[cluster] / sum(self.weights.values())) \
                                            + (self.gamma/self.total_clusters))

        ## Add the updated weights for the cumulative weights 
        self.update_weights()
        
    
    # def select_action_and_update(self, i, current_iteration): ## Could have i be in argument if not a class variable
    #     '''Selects one action and udpates weights and probabilites -- hopefully can get around the problem of only being able
    #     to select one cluster each'''
    #     sorted_probabilities = sorted(self.probabilities.items(), key=lambda item: item[1], reverse=True)
    #     print('Sorted Probabilites: %s'%( sorted_probabilities))
        
    #     action_cost, mol_cost, action_reward, action_row = self.get_action(sorted_probabilities[i][0])
        
    #     if(len(action_row) != 0): ## should it be or?
            
    #         self.rewards[sorted_probabilities[i][0]] = abs(action_reward / sorted_probabilities[i][1])
    #         self.costs[sorted_probabilities[i][0]] = abs(action_cost / sorted_probabilities[i][1])

    #         ### Add actions/rewards to gains/losses and actions_taken
    #         self.gains += action_reward
    #         self.losses += mol_cost
            
    #         self.iteration_cost += mol_cost
    #         self.total_actions.append((current_iteration, sorted_probabilities[i][0], action_reward, mol_cost))

    #         ## Update v before probabilities --- I feel like I need to update V everytime but I'm unsure
    #         self.check_and_update()
    #         print('V: %s'%(self.v))
    #         print('Set S: %s'%(self.set_S))
            
    #         exponent = ((self.num_chosen_clusters * self.gamma) / self.total_clusters) \
    #                                                     * ((self.rewards[sorted_probabilities[i][0]] - self.costs[sorted_probabilities[i][0]])) 
    #                                                     #* self.set_identity_function(sorted_probabilities[i][0])) 
    #         print('Cluster: %s'%(sorted_probabilities[i][0]))
    #         print('Weights: %s'%(self.weights[sorted_probabilities[i][0]]))
    #         print('Exponent: %s'%(exponent))
    #         print('Weights to Exp: %s' %(self.weights[sorted_probabilities[i][0]] * math.exp(exponent)))
    #         ## Update the weight
    #         self.weights[sorted_probabilities[i][0]] = self.weights[sorted_probabilities[i][0]] * math.exp(exponent)

    #         print('Updated Weights: %s'%(self.weights[sorted_probabilities[i][0]]))
    #         ## Update probability for that cluster
    #         self.probabilities[sorted_probabilities[i][0]] = self.num_chosen_clusters \
    #                                         * ((1 - self.gamma) * (self.weights[sorted_probabilities[i][0]] / sum(self.weights)) \
    #                                          + (self.gamma/self.total_clusters))
    #         print('Updated Probability: %s \n'%(self.probabilities[sorted_probabilities[i][0]]))
            
    #         ## Potentially update the i
    #         #i += 1
    #         return action_row
        
    #     else:
    #         i += 1 ## I feel like this should be self.iteration_i -- should be a global variable
    #         return self.select_action_and_update(i, current_iteration)
            
        
        
        
    # def select_actions(self, current_iteration):
    #     ''' Get the actions'''
    #     i = 0
    #     iteration_rows = []
    #     while((self.iteration_cost < self.budget) or (len(iteration_rows) >= self.plate_size)):
    #         action_row = self.select_action_and_update(i, current_iteration)
    #         if(self.iteration_cost > self.budget):
    #             break
    #         ## Update the actions
    #         iteration_rows.append(action_row)
            
    #     self.iteration_actions = pd.concat(iteration_rows, ignore_index=True)
    #     self.total_gains.append(self.gains)
    #     self.total_losses.append(self.losses)
    

    def reward_function(self, activity):
        ''' Reward Function (tweak as needed)'''
        return activity

    def tiebreaker(self, candidate_rows):
        ''' Function for tiebreaker when there are multiple of the same clusters'''
        ''' Modify the diversity calculation to be the cluster diversity since the activity column already takes into account the diversity a bit''' 
        #candidate_rows['Activity_Diversity'] = candidate_rows[[self.activity_column, 'Diversity']].dot([0.5, 0.5])
        sorted_candidate_rows = candidate_rows.sort_values(by=['Activity_Diversity'], ascending=False)
        #sorted_candidate_rows = candidate_rows.sort_values(by=[self.activity_column], ascending=False)
        #sorted_candidate_rows = candidate_rows.sort_values(by=['priceUsd'], ascending=True)
        #sorted_candidate_rows.reset_index(inplace=True)
        return sorted_candidate_rows.iloc[0].to_frame().T

    def get_action(self, action_cluster): 
        ''' Get all the information from the candidate_df for each action'''
        candidate_row = self.candidate_df.loc[self.candidate_df[self.cluster_column] == action_cluster]
        #print('Candidate Row: %s'%(candidate_row))
        
        if(len(candidate_row) > 0): ## There is a row for the cluster chosen
            if(len(candidate_row) > 1):
                #### I need a tiebreaker here
                candidate_row = self.tiebreaker(candidate_row)
    
            action_cost = candidate_row['Cost'].item()
            mol_cost = candidate_row['priceUsd'].item()
            action_reward = self.reward_function(candidate_row[self.activity_column].item()) ## Tweak as needed 
            ## Drop candidate_row from dataframe so it can't be chosen again
            #print('Pre Drop: %s'%(self.candidate_df))
            self.candidate_df.drop(candidate_row.index, inplace=True)
            #print('Post Drop: %s'%(self.candidate_df))
    
            return action_cost, mol_cost, action_reward, candidate_row
        elif(len(self.candidate_df) == 0):
            return 0,0,0, pd.DataFrame()

        else:
            ## Redraw arm if the orginal arm has no more values in its cluster
            #print('Candidate Row: %s'%(candidate_row))
            new_arm = self.draw_extra_arm(batch_size=1)[0]

            if(new_arm is None):
                return 0,0,0,pd.DataFrame()
            #print('Arm: %s'%(new_arm))
            return self.get_action(action_cluster = new_arm)
            #return 0,0,0, candidate_row

    def set_identity_function(self, i):
        ''' Used as the identity function for determining if an index is in set S'''
        if(i in  self.set_S):
            return 1
        else:
            return 0

    def assign_weights(self):
        '''Update the Weights after each run -- for each new dataframe ''' 
        ### Intiialize the weights
        #self.weights = [0 for i in range(self.total_clusters + 1)]
        #self.weights = defaultdict(float)
        #print(f"total_clusters: {self.total_clusters}, max cluster label: {max(self.clusters_present)}")
        ### Update the weights after assignment
        for i in self.clusters_present:
            if self.weights[i] == 0:
                self.weights[i] = 1
            if i in self.cum_weights and self.cum_weights[i] != 0:
                self.weights[i] = self.cum_weights[i]

    def update_weights(self):
        ''' Updated the cum weights after each run '''
        # for i in range(len(self.weights)):
        for i in self.weights:
            if(self.weights[i] != 0):
                self.cum_weights[i] = self.weights[i]

    def update_dataframe(self, dataframe):
        '''Update the dataframe and chosen clusters to new results after each iteration'''
        self.candidate_df = dataframe.copy()
        #print('Update Dataframe: %s'%(self.candidate_df))
        #print('Update Dataframe Columns: %s'%(self.candidate_df.columns))
        self.num_chosen_clusters = len(np.unique(dataframe[self.cluster_column]))
        self.clusters_present = list(np.unique(self.candidate_df[self.cluster_column]))

        self.candidate_df['Cost'] = self.candidate_df['priceUsd'] / max(self.candidate_df['priceUsd'])
        self.candidate_df['Cluster Diversity'] = 0.0
        self.iteration_actions = pd.DataFrame(columns=self.candidate_df.columns)

        self.total_clusters = max(self.total_clusters, max(self.clusters_present))

        ### Update the cum_weights before updating completely
        #self.update_weights() ## Could move to at the end of run_bandit, but unsure its needed there
        self.assign_weights()



    
    # def update_environment(self):
    #     ''' Update the mulit-armed bandit environment for the next iteration '''

    #     current_weights = self.weights
    #     ## Update the weights with rewards and costs
    #     print('Update environment')
    #     self.weights = [abs(current_weights[i] ** (((self.num_chosen_clusters * self.gamma) / self.total_clusters) 
    #                                            * ((self.rewards[i] - self.costs[i])* self.set_identity_function(i)))) for i in range(len(current_weights))]

    #     ## Reset all variables that should be reset after each iteration
    #     self.rewards = [0 for i in range(self.total_clusters + 1)]
    #     self.costs = [0 for i in range(self.total_clusters + 1)]
    #     self.iteration_actions = []
    #     self.gains = 0
    #     self.losses = 0

    def update_v(self):
        ''' Function to get v --- might need it within single updates'''
        alpha = (1 / self.num_chosen_clusters) - (self.gamma / self.total_clusters)
        # Sort weights in descending order
        #w_sorted = np.sort(self.weights)[::-1]
        w_sorted = np.sort(list(self.weights.values()))[::-1]
        # Pad with infinity at the top and zero at the bottom
        w_ext = np.concatenate(([np.inf], w_sorted, [0.0]))
        # Precompute suffix sums C_m = sum_{i=m+1}^N w_(i)(t)
        suffix_sums = np.cumsum(w_sorted[::-1])[::-1]
        suffix_sums = np.concatenate((suffix_sums, [0.0]))  # length N+1
        # Check each candidate v_{t,m}
        for m in range(self.total_clusters + 1):
            denom = 1 - self.gamma - alpha * m
            if denom <= 0:
                continue
            C_m = suffix_sums[m]  # sum from m+1 to N
            v_candidate = (alpha * C_m) / denom
            if w_ext[m] >= v_candidate >= w_ext[m + 1]:
                return v_candidate

        raise ValueError("No valid v_t found.")

    # def update_v(self):
    #     tol=1e-8
    #     max_iter=100
    #         # alpha from the paper
    #     alpha = (1 / self.num_chosen_clusters) - (self.gamma / self.total_clusters)

    #     # Target RHS
    #     rhs = (1 - self.gamma) / alpha

    #     # Search interval for v
    #     v_min = 1e-12
    #     v_max = max(self.weights) * 10 + 1.0  # safe upper bound

    #     # Bisection loop
    #     for _ in range(max_iter):
    #         v_mid = 0.5 * (v_min + v_max)
    #         if (np.sum(np.minimum(1.0, max(self.weights) / v_mid)) - rhs) > 0:   # too many arms "fit", need larger v
    #             v_min = v_mid
    #         else:              # too few arms fit, need smaller v
    #             v_max = v_mid
    #         if v_max - v_min < tol:
    #             return v_mid

    #     return v_mid  # fallback

    def check_and_update(self):
        ''' This is the initial if/else loop that will update v and reset the set '''
        self.v = self.update_v()

        self.set_S = self.get_set()
        for i in self.set_S:
            self.weights[i] = self.v

        
    def run_bandit(self, current_iteration):
        ''' Run the bandit algorithm'''
        print('##############################')
        #print('Iteration: %s'%(current_iteration))

        if(self.check_if() == True):
            # self.v = [abs((self.weights[i] / (1 - self.gamma)) * ((1 / self.num_chosen_clusters) - (self.gamma / self.total_clusters))) 
            #           for i in range(len(self.weights))]
            print('Check-if: %s'%(self.check_if()))
            self.v = self.update_v()

            self.set_S = self.get_set()
            for i in self.set_S:
                if(i in self.clusters_present):
                    self.weights[i] = self.v
        else:
            self.set_S = []
        
        print('---------------------- \n')
        print('Set: %s'%(self.set_S))
        print('---------------------- \n')
        print('Clusters Present: %s'%(self.clusters_present))
        print('---------------------- \n')
        # print('Weights: %s'%(self.weights))
        # print('---------------------- \n')
        print('V: %s'%(self.v))
        print('---------------------- \n')
        ## Trying to diagnose why it started to return nan for weights -> probabilities
        # for i in range(len(self.weights)):
        #     if(np.isnan(self.weights[i])):
        #         self.weights[i] = float(1)

        print(f'Total Clusters: {self.total_clusters}\n')

        #print('Pre-Activity Add: %s'%(self.candidate_df))
        self.calculate_cluster_diversity()
        self.candidate_df['Activity_Diversity'] = self.candidate_df[[self.activity_column, 'Cluster Diversity']].dot([0.5, 0.5])
        #print('Post Activity - Pre Probability: %s'%(self.candidate_df))
        ## Calculate the probabilities
        self.calculate_probabilities()
        #print('Post Probability - Pre Actions: %s'%(self.candidate_df))
        ## Play the Arms
        #self.draw_arm(batch_size=self.plate_size)
        self.select_actions(current_iteration)
        #print('Post Actions: %s'%(self.candidate_df))
        ## Reset the environment
        self.iteration_cost = 0
        self.set_S = []

        ## Update the environment 
        #self.update_environment()

        return self.iteration_actions