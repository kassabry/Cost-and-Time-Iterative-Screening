'''
The purppose of this code is to combine the results from the jobs and plot the desired metrics.

It sits at the end of the DAG and should have access to all the data.
'''


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import csv
import argparse
from pipeline_utils import *

if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument('--directory', action='store', dest='directory', required=True)
    parser.add_argument('--smiles_column', action='store', dest='smiles_column', required=True)
    parser.add_argument('--target', action='store', dest='target', required=True)
    parser.add_argument('--random', action='store', dest='rand', required=True, default='False')
    parser.add_argument('--knapsack', action='store', dest='knap', required=True, default='False')
    parser.add_argument('--bandit', action='store', dest='bandit', required=True, default='False')
    parser.add_argument('--budget_unaware', action='store', dest='aware', required=True, default='False')
    parser.add_argument('--greedy_cost', action='store', dest='greedy_cost', required=True, default='False')
    parser.add_argument('--greedy_activity', action='store', dest='greedy_activity', required=True, default='False')

    given_args = parser.parse_args()
    output_directory = given_args.directory

    random_present = str_to_bool(given_args.rand)
    knapsack_present = str_to_bool(given_args.knap)
    bandit_present = str_to_bool(given_args.bandit)
    budget_unaware = str_to_bool(given_args.aware)
    greedy_cost = str_to_bool(given_args.greedy_cost)
    greedy_activity = str_to_bool(given_args.greedy_activity)

    smiles_column = given_args.smiles_column
    target_name = given_args.target

    retrieved_dict = {}
    total_retrieved_dict = {}
    unique_retrieved_dict = {}
    total_unique_retrieved_dict = {}
    mean_prices = {}
    max_prices = {}

    fit_timer = {}
    batch_timer ={}
    update_timer = {}

    mean_uncertainties = {}
    max_uncertainties = {}

    max_iteration = []
    ## Adding vertical lines to distinguish different milestones
    cost_milestones = [5000,10000,25000,50000,75000]
    iteration_milestones = {}

    print('Plotting the Data.')

    if(random_present == True):
        bo_rand = pd.read_csv(output_directory + '_random/random/all_bo_random.csv', header=0)
        double_rand = pd.read_csv(output_directory + '_random/random/all_double_random.csv', header=0)
        rand_uncertainties = pd.read_csv(output_directory + '_random/random/total_uncertainties.csv', header=0) 
        rand_timers = pd.read_csv(output_directory + '_random/random/bayesian_timers.csv', header=0)
        ## Getting timers for Bayesian Runs
        fit_timer['Random'] = rand_timers['Fitting Time']
        batch_timer['Random'] = rand_timers['Batch Suggestion Time']
        update_timer['Random'] = rand_timers['Update Model Time']

        ## Get uncertainities for specific Bayesian Runs
        rand_mean_uncertain, rand_max_uncertain = get_iteration_uncertainties(rand_uncertainties, max(rand_uncertainties['Iteration'])+1)
        mean_uncertainties['Random'] = rand_mean_uncertain
        max_uncertainties['Random'] = rand_max_uncertain

        ## Getting the number of activites retrieved and adding them to a dict for plotting
        bo_rand_retreived = count_retrieved(bo_rand, target_name)
        double_rand_retrieved = count_retrieved(double_rand, target_name)
        total_bo_rand_retreived = count_total_retrieved(bo_rand, target_name)
        total_double_rand_retrieved = count_total_retrieved(double_rand, target_name)
        retrieved_dict['Random + Random'] = bo_rand_retreived
        retrieved_dict['BO + Random'] = bo_rand_retreived
        total_retrieved_dict['Random + Random'] = total_bo_rand_retreived
        total_retrieved_dict['BO + Random'] = total_double_rand_retrieved

        bo_rand_unique_retrieved, bo_rand_total_unique_retrieved = count_unique_retrieved(bo_rand, smiles_column, target_name, max(bo_rand['Iteration'])+1)
        double_rand_unique_retrieved, double_rand_total_unique_retrieved = count_unique_retrieved(double_rand, smiles_column, target_name, max(double_rand['Iteration'])+1)

        unique_retrieved_dict['Random + Random'] = bo_rand_unique_retrieved
        unique_retrieved_dict['BO + Random'] = double_rand_unique_retrieved
        total_unique_retrieved_dict['Random + Random'] = bo_rand_total_unique_retrieved
        total_unique_retrieved_dict['BO + Random'] = double_rand_total_unique_retrieved

        ## Getting the mean/max prices for the iterations and adding them to a dict for plotting
        bo_rand_mean, bo_rand_max = get_iteration_prices(bo_rand, max(bo_rand['Iteration'])+1)
        double_rand_mean, double_rand_max = get_iteration_prices(double_rand, max(double_rand['Iteration'])+1)
        mean_prices['Random + Random'] = double_rand_mean
        mean_prices['BO + Random'] = bo_rand_mean
        max_prices['Random + Random'] = double_rand_max
        max_prices['BO + Random'] = bo_rand_max

        ## Cost Milestone Calculation
        bo_rand_iteration_milestones = get_milestone_iterations(bo_rand, cost_milestones)
        double_rand_iteration_milestones = get_milestone_iterations(bo_rand, cost_milestones)
        iteration_milestones['Random + Random'] = double_rand_iteration_milestones
        iteration_milestones['BO + Random'] = bo_rand_iteration_milestones

        max_iteration.append(max(max(bo_rand['Iteration'])+1, max(double_rand['Iteration'])+1))

    
    if(knapsack_present == True):
        bo_knap = pd.read_csv(output_directory + '_knapsack/knapsack/all_bo_knapsack.csv', header=0)
        bo_knap_no_div = pd.read_csv(output_directory + '_knapsack/knapsack/all_bo_knapsack_no_diversity.csv', header=0)
        rand_knap = pd.read_csv(output_directory + '_knapsack/knapsack/all_rand_knapsack.csv', header=0)
        rand_knap_no_div = pd.read_csv(output_directory + '_knapsack/knapsack/all_rand_knapsack_no_diversity.csv', header=0)
        knap_uncertainties = pd.read_csv(output_directory + '_knapsack/knapsack/total_uncertainties.csv', header=0) 
        knap_timers = pd.read_csv(output_directory + '_knapsack/knapsack/bayesian_timers.csv', header=0)
        ## Getting timers for Bayesian Runs
        fit_timer['Knapsack'] = knap_timers['Fitting Time']
        batch_timer['Knapsack'] = knap_timers['Batch Suggestion Time']
        update_timer['Knapsack'] = knap_timers['Update Model Time']

        ## Get uncertainities for specific Bayesian Runs
        knap_mean_uncertain, knap_max_uncertain = get_iteration_uncertainties(knap_uncertainties, max(knap_uncertainties['Iteration'])+1)
        mean_uncertainties['Knapsack'] = knap_mean_uncertain
        max_uncertainties['Knapsack'] = knap_max_uncertain

        ## Getting the number of activites retrieved and adding them to a dict for plotting
        bo_knap_retreived = count_retrieved(bo_knap, target_name)
        bo_knap_no_div_retrieved = count_retrieved(bo_knap_no_div, target_name)
        rand_knap_retreived = count_retrieved(rand_knap, target_name)
        rand_knap_no_div_retrieved = count_retrieved(rand_knap_no_div, target_name)
        retrieved_dict['Random + Knapsack'] = rand_knap_retreived
        retrieved_dict['Random + Knapsack (No Diversity)'] = rand_knap_no_div_retrieved
        retrieved_dict['BO + Knapsack'] = bo_knap_retreived
        retrieved_dict['BO + Knapsack (No Diversity)'] = bo_knap_no_div_retrieved

        total_bo_knap_retreived = count_total_retrieved(bo_knap, target_name)
        total_bo_knap_no_div_retrieved = count_total_retrieved(bo_knap_no_div, target_name)
        total_rand_knap_retreived = count_total_retrieved(rand_knap, target_name)
        total_rand_knap_no_div_retrieved = count_total_retrieved(rand_knap_no_div, target_name)
        total_retrieved_dict['Random + Knapsack'] = total_rand_knap_retreived
        total_retrieved_dict['Random + Knapsack (No Diversity)'] = total_rand_knap_no_div_retrieved
        total_retrieved_dict['BO + Knapsack'] = total_bo_knap_retreived
        total_retrieved_dict['BO + Knapsack (No Diversity)'] = total_bo_knap_no_div_retrieved

        bo_knap_unique_retrieved, bo_knap_total_unique_retrieved = count_unique_retrieved(bo_knap, smiles_column, target_name, max(bo_knap['Iteration'])+1)
        bo_knap_no_div_unique_retrieved, bo_knap_no_div_total_unique_retrieved = count_unique_retrieved(bo_knap_no_div, smiles_column, target_name, max(bo_knap_no_div['Iteration'])+1)
        rand_knap_unique_retrieved, rand_knap_total_unique_retrieved = count_unique_retrieved(rand_knap, smiles_column, target_name, max(rand_knap['Iteration'])+1)
        rand_knap_no_div_unique_retrieved, rand_knap_no_div_total_unique_retrieved = count_unique_retrieved(rand_knap_no_div, smiles_column, target_name, max(rand_knap_no_div['Iteration'])+1)

        unique_retrieved_dict['BO + Knapsack'] = bo_knap_unique_retrieved
        unique_retrieved_dict['BO + Knapsack (No Diversity)'] = bo_knap_no_div_unique_retrieved
        unique_retrieved_dict['Random + Knapsack'] = rand_knap_unique_retrieved
        unique_retrieved_dict['Random + Knapsack (No Diversity)'] = rand_knap_no_div_unique_retrieved

        total_unique_retrieved_dict['BO + Knapsack'] = bo_knap_total_unique_retrieved
        total_unique_retrieved_dict['BO + Knapsack (No Diversity)'] = bo_knap_no_div_total_unique_retrieved
        total_unique_retrieved_dict['Random + Knapsack'] = rand_knap_total_unique_retrieved
        total_unique_retrieved_dict['Random + Knapsack (No Diversity)'] = rand_knap_no_div_total_unique_retrieved

        ## Getting the mean/max prices for the iterations and adding them to a dict for plotting
        bo_knap_mean, bo_knap_max = get_iteration_prices(bo_knap, max(bo_knap['Iteration'])+1)
        bo_knap_no_div_mean, bo_knap_no_div_max = get_iteration_prices(bo_knap_no_div, max(bo_knap_no_div['Iteration'])+1)
        rand_knap_mean, rand_knap_max = get_iteration_prices(rand_knap, max(rand_knap['Iteration'])+1)
        rand_knap_no_div_mean, rand_knap_no_div_max = get_iteration_prices(rand_knap_no_div, max(rand_knap_no_div['Iteration'])+1)

        mean_prices['Random + Knapsack'] = rand_knap_mean
        mean_prices['Random + Knapsack (No Diversity)'] = rand_knap_no_div_mean
        mean_prices['BO + Knapsack'] = bo_knap_mean
        mean_prices['BO + Knapsack (No Diversity)'] = bo_knap_no_div_mean
        max_prices['Random + Knapsack'] = rand_knap_max
        max_prices['Random + Knapsack (No Diversity)'] = rand_knap_no_div_max
        max_prices['BO + Knapsack'] = bo_knap_max
        max_prices['BO + Knapsack (No Diversity)'] = bo_knap_no_div_max

        ## Cost Milestone Calculation
        bo_knap_iteration_milestones = get_milestone_iterations(bo_knap, cost_milestones)
        bo_knap_no_div_iteration_milestones = get_milestone_iterations(bo_knap_no_div, cost_milestones)
        rand_knap_iteration_milestones = get_milestone_iterations(rand_knap, cost_milestones)
        rand_knap_no_div_iteration_milestones = get_milestone_iterations(rand_knap_no_div, cost_milestones)
        iteration_milestones['BO + Knapsack'] = bo_knap_iteration_milestones
        iteration_milestones['BO + Knapsack (No Diversity)'] = bo_knap_no_div_iteration_milestones
        iteration_milestones['Random + Knapsack'] = rand_knap_iteration_milestones
        iteration_milestones['Random + Knapsack (No Diversity)'] = rand_knap_no_div_iteration_milestones

        max_iteration.append(max(max(bo_knap['Iteration'])+1, max(bo_knap_no_div['Iteration'])+1, max(rand_knap['Iteration'])+1, max(rand_knap_no_div['Iteration'])+1))


    if(bandit_present == True):
        bo_bandit = pd.read_csv(output_directory + '_bandit/bandit/bo_bandit_selected_points.csv', header=0)
        bandit_uncertainties = pd.read_csv(output_directory + '_bandit/bandit/total_uncertainties.csv', header=0) 
        bandit_timers = pd.read_csv(output_directory + '_bandit/bandit/bayesian_timers.csv', header=0)
        ## Getting timers for Bayesian Runs
        fit_timer['Bandit'] = bandit_timers['Fitting Time']
        batch_timer['Bandit'] = bandit_timers['Batch Suggestion Time']
        update_timer['Bandit'] = bandit_timers['Update Model Time']
        ## Get uncertainities for specific Bayesian Runs
        bandit_mean_uncertain, bandit_max_uncertain = get_iteration_uncertainties(bandit_uncertainties, (max(bandit_uncertainties['Iteration'])+1))
        mean_uncertainties['Bandit'] = bandit_mean_uncertain
        max_uncertainties['Bandit'] = bandit_max_uncertain

        ## Getting the number of activites retrieved and adding them to a dict for plotting
        bo_bandit_retreived = count_retrieved(bo_bandit, target_name)
        total_bo_bandit_retrieved = count_total_retrieved(bo_bandit, target_name)
        bo_bandit_unique_retrieved, bo_bandit_total_unique_retrieved = count_unique_retrieved(bo_bandit, smiles_column, target_name, max(bo_bandit['Iteration'])+1)

        retrieved_dict['BO + Bandit'] = bo_bandit_retreived
        total_retrieved_dict['BO + Bandit'] = total_bo_bandit_retrieved
        
        unique_retrieved_dict['BO + Bandit'] = bo_bandit_unique_retrieved
        total_unique_retrieved_dict['BO + Bandit'] = bo_bandit_total_unique_retrieved

        ## Getting the mean/max prices for the iterations and adding them to a dict for plotting
        bo_bandit_mean, bo_bandit_max = get_iteration_prices(bo_bandit, max(bo_bandit['Iteration'])+1)

        mean_prices['BO + Bandit'] = bo_bandit_mean
        max_prices['BO + Bandit'] = bo_bandit_max

        ## Cost Milestone Calculations
        bo_bandit_iteration_milestones = get_milestone_iterations(bo_bandit, cost_milestones)
        iteration_milestones['BO + Bandit'] = bo_bandit_iteration_milestones

        max_iteration.append(max(bo_bandit['Iteration'])+1)

    if(budget_unaware == True):
        #print('Budget Unaware')
        bo_bandit_unaware = pd.read_csv(output_directory + '_bandit_unaware/bandit_unaware/bo_bandit_selected_points.csv', header=0)
        bandit_uncertainties_unaware = pd.read_csv(output_directory + '_bandit_unaware/bandit_unaware/total_uncertainties.csv', header=0) 
        bandit_unaware_timers = pd.read_csv(output_directory + '_bandit_unaware/bandit_unaware/bayesian_timers.csv', header=0)
        ## Getting timers for Bayesian Runs
        fit_timer['Bandit Budget Unaware'] = bandit_unaware_timers['Fitting Time']
        batch_timer['Bandit Budget Unaware'] = bandit_unaware_timers['Batch Suggestion Time']
        update_timer['Bandit Budget Unaware'] = bandit_unaware_timers['Update Model Time']
        ## Get uncertainities for specific Bayesian Runs
        bandit_mean_uncertain_unaware, bandit_max_uncertain_unaware = get_iteration_uncertainties(bandit_uncertainties_unaware, (max(bandit_uncertainties_unaware['Iteration'])+1))
        mean_uncertainties['Bandit Budget Unaware'] = bandit_mean_uncertain_unaware
        max_uncertainties['Bandit Budget Unaware'] = bandit_max_uncertain_unaware

        ## Getting the number of activites retrieved and adding them to a dict for plotting
        bo_bandit_retreived_unaware = count_retrieved(bo_bandit_unaware, target_name)
        total_bo_bandit_retreived_unaware = count_total_retrieved(bo_bandit_unaware, target_name)
        bandit_unaware_unique_retrieved, bandit_unaware_total_unique_retrieved = count_unique_retrieved(bo_bandit_unaware, smiles_column, target_name, max(bo_bandit_unaware['Iteration'])+1)

        retrieved_dict['BO + Budget Unaware Bandit'] = bo_bandit_retreived_unaware
        total_retrieved_dict['BO + Budget Unaware Bandit'] = total_bo_bandit_retreived_unaware

        unique_retrieved_dict['BO + Budget Unaware Bandit'] = bandit_unaware_unique_retrieved
        total_unique_retrieved_dict['BO + Budget Unaware Bandit'] = bandit_unaware_total_unique_retrieved

        ## Getting the mean/max prices for the iterations and adding them to a dict for plotting
        bo_bandit_mean_unaware, bo_bandit_max_unaware = get_iteration_prices(bo_bandit_unaware, max(bo_bandit_unaware['Iteration'])+1)

        mean_prices['BO + Budget Unaware Bandit'] = bo_bandit_mean_unaware
        max_prices['BO + Budget Unaware Bandit'] = bo_bandit_max_unaware

        ## Cost Milestone Calculation
        bo_bandit_unaware_iteration_milestones = get_milestone_iterations(bo_bandit_unaware, cost_milestones)
        iteration_milestones['BO + Budget Unaware Bandit'] = bo_bandit_unaware_iteration_milestones

        max_iteration.append(max(bo_bandit_unaware['Iteration'])+1)

    if(greedy_cost == True):
        greedy_cost_results = pd.read_csv(output_directory + '_greedy_cost/greedy_cost/bo_greedy_points.csv', header=0)
        greedy_cost_uncertainties = pd.read_csv(output_directory + '_greedy_cost/greedy_cost/total_uncertainties.csv', header=0)
        greedy_cost_timers = pd.read_csv(output_directory + '_greedy_cost/greedy_cost/bayesian_timers.csv', header=0)
        ## Getting timers for Bayesian Runs
        fit_timer['Cost Greedy'] = greedy_cost_timers['Fitting Time']
        batch_timer['Cost Greedy'] = greedy_cost_timers['Batch Suggestion Time']
        update_timer['Cost Greedy'] = greedy_cost_timers['Update Model Time'] 
        ## Get uncertainities for specific Bayesian Runs
        greedy_cost_mean_uncertain, greedy_cost_max_uncertain = get_iteration_uncertainties(greedy_cost_uncertainties, (max(greedy_cost_uncertainties['Iteration'])+1))
        mean_uncertainties['Cost Greedy'] = greedy_cost_mean_uncertain
        max_uncertainties['Cost Greedy'] = greedy_cost_max_uncertain

        ## Getting the number of activites retrieved and adding them to a dict for plotting
        greedy_cost_retreived = count_retrieved(greedy_cost_results, target_name)
        total_greedy_cost_retreived = count_total_retrieved(greedy_cost_results, target_name)
        greedy_cost_unique_retrieved, greedy_cost_total_unique_retrieved = count_unique_retrieved(greedy_cost_results, smiles_column, target_name, max(greedy_cost_results['Iteration'])+1)

        retrieved_dict['BO + Cost Greedy'] = greedy_cost_retreived
        total_retrieved_dict['BO + Cost Greedy'] = total_greedy_cost_retreived
        
        unique_retrieved_dict['BO + Cost Greedy'] = greedy_cost_unique_retrieved
        total_unique_retrieved_dict['BO + Cost Greedy'] = greedy_cost_total_unique_retrieved

        ## Getting the mean/max prices for the iterations and adding them to a dict for plotting
        greedy_cost_mean, greedy_cost_max = get_iteration_prices(greedy_cost_results, max(greedy_cost_results['Iteration'])+1)

        mean_prices['BO + Cost Greedy'] = greedy_cost_mean
        max_prices['BO + Cost Greedy'] = greedy_cost_max

        ## Cost Milestone Calculations
        greedy_cost_iteration_milestones = get_milestone_iterations(greedy_cost_results, cost_milestones)
        iteration_milestones['BO + Cost Greedy'] = greedy_cost_iteration_milestones

        max_iteration.append(max(greedy_cost_results['Iteration'])+1)

    if(greedy_activity == True):
        greedy_activity_results = pd.read_csv(output_directory + '_greedy_activity/greedy_activity/bo_greedy_points.csv', header=0)
        greedy_activity_uncertainties = pd.read_csv(output_directory + '_greedy_activity/greedy_activity/total_uncertainties.csv', header=0) 
        greedy_activity_timers = pd.read_csv(output_directory + '_greedy_activity/greedy_activity/bayesian_timers.csv', header=0)
        ## Getting timers for Bayesian Runs
        fit_timer['Activity Greedy'] = greedy_activity_timers['Fitting Time']
        batch_timer['Activity Greedy'] = greedy_activity_timers['Batch Suggestion Time']
        update_timer['Activity Greedy'] = greedy_activity_timers['Update Model Time'] 

        ## Get uncertainities for specific Bayesian Runs
        greedy_activity_mean_uncertain, greedy_activity_max_uncertain = get_iteration_uncertainties(greedy_activity_uncertainties, (max(greedy_activity_uncertainties['Iteration'])+1))
        mean_uncertainties['Activity Greedy'] = greedy_activity_mean_uncertain
        max_uncertainties['Activity Greedy'] = greedy_activity_max_uncertain

        ## Getting the number of activites retrieved and adding them to a dict for plotting
        greedy_activity_retreived = count_retrieved(greedy_activity_results, target_name)
        total_greedy_activity_retreived = count_total_retrieved(greedy_activity_results, target_name)
        greedy_activity_unique_retrieved, greedy_activity_total_unique_retrieved = count_unique_retrieved(greedy_activity_results, smiles_column, target_name, max(greedy_activity_results['Iteration'])+1)

        retrieved_dict['BO + Activity Greedy'] = greedy_activity_retreived
        total_retrieved_dict['BO + Activity Greedy'] = total_greedy_activity_retreived
        
        unique_retrieved_dict['BO + Activity Greedy'] = greedy_activity_unique_retrieved
        total_unique_retrieved_dict['BO + Activity Greedy'] = greedy_activity_total_unique_retrieved

        ## Getting the mean/max prices for the iterations and adding them to a dict for plotting
        greedy_activity_mean, greedy_activity_max = get_iteration_prices(greedy_activity_results, max(greedy_activity_results['Iteration'])+1)

        mean_prices['BO + Activity Greedy'] = greedy_activity_mean
        max_prices['BO + Activity Greedy'] = greedy_activity_max

        ## Cost Milestone Calculations
        greedy_activity_iteration_milestones = get_milestone_iterations(greedy_activity_results, cost_milestones)
        iteration_milestones['BO + Activity Greedy'] = greedy_activity_iteration_milestones

        max_iteration.append(max(greedy_activity_results['Iteration'])+1)


    ## Plotting all the Retreived Values
    os.makedirs(output_directory + '/charts/', exist_ok = True)
    print('Max Iterations: %s'%(max_iteration))
    index_iterations = [i for i in range(max(max_iteration))]

    ## Plotting the timers
    fit_timer_title = 'Time taken for fitting the Bayesian Optimzer at each iteration'
    batch_timer_title = 'Time taken to select the potential molecules at each iteration'
    update_timer_title = 'Time taken to update the Bayeisan Optimizer at each iteration'
    plot_values(fit_timer, output_directory + '/charts/fit_timers.png', index_iterations, 'Iterations', 'Time(s)', fit_timer_title, graph_type='line')
    plot_values(batch_timer, output_directory + '/charts/batch_selection_timer.png', index_iterations, 'Iterations', 'Time(s)', batch_timer_title, graph_type='line')
    plot_values(update_timer, output_directory + '/charts/update_model_timer.png', index_iterations, 'Iterations', 'Time(s)', update_timer_title, graph_type='line')

    #print(index_iterations)
    per_iteration_actives_title = 'Actives Retrieved at each Iteration'
    plot_values(retrieved_dict, output_directory + '/charts/positive_retrieved_per_iteration.png', index_iterations, 'Iterations', 'Number of Actives', per_iteration_actives_title)
    # print(retrieved_dict)
    # print(retrieved_dict.keys())
    # ### Plotting Actives Retrieved 
    # # retreived_df = pd.DataFrame(retrieved_dict, columns=list(retrieved_dict.keys()), index=index_iterations)
    # # retreived_df.plot.bar()
    # # common x axis length
    # max_len = max(len(v) for v in retrieved_dict.values())
    # x_base = np.arange(1, max_len + 1)
    # names = list(retrieved_dict.keys())
    # n_series = len(names)
    # width = 0.8 / n_series   # total bar width 0.8 split among series
    # plt.figure(figsize=(8, 4))
    # for i, name in enumerate(names):
    #     vals = retrieved_dict[name]
    #     x = x_base[:len(vals)] + (i - (n_series-1)/2) * width   # center groups on integer ticks
    #     plt.bar(x, vals, width=width, label=name)
    # plt.xlabel('Iterations')
    # plt.ylabel('Number of Actives Retrieved')
    # plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    # plt.tight_layout()
    # plt.savefig(output_directory + '/charts/positive_retrieved_per_iteration.png')
    # #plt.show()
    # plt.close()
    
    ### Plotting Total Actives Retrieved 
    total_actives_title = 'Total Actives Retrieved by Iteration'
    plot_values(total_retrieved_dict, output_directory + '/charts/total_positive_retrieved_per_iteration.png', index_iterations, 'Iterations', 'Number of Actives', total_actives_title)
    # retreived_df = pd.DataFrame(total_retrieved_dict, columns=list(total_retrieved_dict.keys()), index=index_iterations)
    # retreived_df.plot.bar()
    # plt.xlabel('Iterations')
    # plt.ylabel('Total Number of Actives Retrieved')
    # plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    # plt.tight_layout()
    # plt.savefig(output_directory + '/charts/total_positive_retrieved_per_iteration.png')
    # #plt.show()
    # plt.close()

    ### Plotting Unique Actives 
    #print('Unique: %s'%(unique_retrieved_dict))
    #print('Total Unique: %s'%(total_unique_retrieved_dict))
    unique_actives_title = 'Unique Actives Retrieved at each Iteration'
    total_unique_actives_title = 'Total Unique Actives Retrieved by Iteration'
    plot_values(unique_retrieved_dict, output_directory + '/charts/unique_retrieved_per_iteration.png', index_iterations, 'Iterations', 'Number of Actives', unique_actives_title)
    plot_values(total_unique_retrieved_dict, output_directory + '/charts/total_unique_retrieved_per_iteration.png', index_iterations, 'Iterations', 'Number of Actives', total_unique_actives_title)

    ### Plotting Prices with Milestones
    plot_prices_with_milestones(mean_prices, iteration_milestones, cost_milestones, index_iterations, output_directory+'/charts/mean_prices_graph', 'Iterations', 'Price', 'Mean')
    plot_prices_with_milestones(max_prices, iteration_milestones, cost_milestones, index_iterations, output_directory+'/charts/max_prices_graph', 'Iterations', 'Price', 'Max')

    ### Plotting Prices
    mean_prices_title = 'Mean Prices at each Iteration'
    plot_values(mean_prices, output_directory + '/charts/mean_prices_graph.png', index_iterations, 'Iterations', 'Price', mean_prices_title, graph_type='line')
    # mean_prices_df = pd.DataFrame(mean_prices, columns=list(mean_prices.keys()), index=index_iterations)
    # mean_prices_df.plot.line()
    # plt.title('Mean Prices at Each Iteration')
    # plt.xlabel('Iterations')
    # plt.ylabel('Price')
    # plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    # plt.tight_layout()
    # plt.savefig(output_directory + '/charts/mean_prices_graph.png')
    # #plt.show()
    # plt.close()
    max_prices_title = 'Max Prices at each Iteration'
    plot_values(max_prices, output_directory + '/charts/max_prices_graph.png', index_iterations, 'Iterations', 'Price', max_prices_title, graph_type='line')
    # max_prices_df = pd.DataFrame(max_prices, columns=list(max_prices.keys()), index=index_iterations)
    # max_prices_df.plot.line()
    # plt.title('Max Prices at Each Iteration')
    # plt.xlabel('Iterations')
    # plt.ylabel('Price')
    # plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    # plt.tight_layout()
    # plt.savefig(output_directory + '/charts/max_prices_graph.png')
    # #plt.show()
    # plt.close()
    
    ### Plotting the Uncertainty Values
    mean_uncertainties_title = 'Mean Uncertainties at each Iteration'
    plot_values(mean_uncertainties, output_directory + '/charts/mean_activity_uncertainty_graph.png', index_iterations, 'Iterations', 'Uncertainty', mean_uncertainties_title, graph_type='line')
    # mean_uncertainties_df = pd.DataFrame(mean_uncertainties, columns=list(mean_uncertainties.keys()), index=index_iterations)
    # mean_uncertainties_df.plot.line()
    # plt.title('Mean Uncertainties at Each Iteration')
    # plt.xlabel('Iterations')
    # plt.ylabel('Uncertainty')
    # plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    # plt.tight_layout()
    # plt.savefig(output_directory + '/charts/mean_activity_uncertainty_graph.png')
    # #plt.show()
    # plt.close()
    max_uncertainties_title = 'Max Uncertainties at each Iteration'
    plot_values(max_uncertainties, output_directory + '/charts/max_activity_uncertainty_graph.png', index_iterations, 'Iterations', 'Uncertainty', max_uncertainties_title, graph_type='line')
    # max_uncertainties_df = pd.DataFrame(max_uncertainties, columns=list(max_uncertainties.keys()), index=index_iterations)
    # max_uncertainties_df.plot.line()
    # plt.title('Max Uncertainties at Each Iteration')
    # plt.xlabel('Iterations')
    # plt.ylabel('Uncertainty')
    # plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    # plt.tight_layout()
    # plt.savefig(output_directory + '/charts/max_activity_uncertainty_graph.png')
    # #plt.show()
    # plt.close()
    


