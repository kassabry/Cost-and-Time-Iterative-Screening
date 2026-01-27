#! /bin/bash


cluster_id=$1
process_id=$2
seed=$3
aid=$4
full_aid=$5
pruning_amount=$6


#mkdir ${aid}_${seed}_${cluster_id}_${process_id}/
#mkdir output/
if [ -f ${aid}_${seed}_${process_id}_random.tar.gz ]; then
    tar -xzvf ${aid}_${seed}_${process_id}_${pruning_amount}_random.tar.gz
fi
if [ -f ${aid}_${seed}_${process_id}_knapsack.tar.gz ]; then
    tar -xzvf ${aid}_${seed}_${process_id}_${pruning_amount}_knapsack.tar.gz
fi
if [ -f ${aid}_${seed}_${process_id}_bandit.tar.gz ]; then
    tar -xzvf ${aid}_${seed}_${process_id}_${pruning_amount}_bandit.tar.gz 
fi
if [ -f ${aid}_${seed}_${process_id}_bandit_unaware.tar.gz ]; then
    tar -xzvf ${aid}_${seed}_${process_id}_${pruning_amount}_bandit_unaware.tar.gz 
fi
if [ -f ${aid}_${seed}_${process_id}_greedy_cost.tar.gz ]; then
    tar -xzvf ${aid}_${seed}_${process_id}_${pruning_amount}_greedy_cost.tar.gz 
fi
if [ -f ${aid}_${seed}_${process_id}_greedy_activity.tar.gz ]; then
    tar -xzvf ${aid}_${seed}_${process_id}_${pruning_amount}_greedy_activity.tar.gz 
fi

mkdir ${aid}_${seed}_${process_id}_${pruning_amount}/

#python plot_main.py --directory ${aid}_${seed}_${process_id} --smiles_column SMILES --target Keck_Pria_AS_Retest --random True --knapsack True --bandit True --budget_aware False

python plot_main.py --directory ${aid}_${seed}_${process_id} --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES --target PUBCHEM_ACTIVITY_OUTCOME \
                    --random True --knapsack True --bandit True --budget_unaware True --greedy_cost True --greedy_activity True

# python plot_main.py --directory ${aid}_${seed}_${process_id}_${pruning_amount} --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES --target PUBCHEM_ACTIVITY_OUTCOME \
#                     --random False --knapsack False --bandit False --budget_unaware False --greedy_cost True --greedy_activity False

mkdir --parents ${aid}_${seed}_${process_id}_${pruning_amount}/random/; mv ${aid}_${seed}_${process_id}_${pruning_amount}_random/* ${aid}_${seed}_${process_id}_${pruning_amount}/random/
mkdir --parents ${aid}_${seed}_${process_id}_${pruning_amount}/knapsack/;mv ${aid}_${seed}_${process_id}_${pruning_amount}_knapsack/* ${aid}_${seed}_${process_id}_${pruning_amount}/knapsack/
mkdir --parents ${aid}_${seed}_${process_id}_${pruning_amount}/bandit/;mv ${aid}_${seed}_${process_id}_${pruning_amount}_bandit/* ${aid}_${seed}_${process_id}_${pruning_amount}/bandit/
mkdir --parents ${aid}_${seed}_${process_id}_${pruning_amount}/bandit_unaware/;mv ${aid}_${seed}_${process_id}_${pruning_amount}_bandit_unaware/* ${aid}_${seed}_${process_id}_${pruning_amount}/bandit_unaware/
mkdir --parents ${aid}_${seed}_${process_id}_${pruning_amount}/greedy_cost/;mv ${aid}_${seed}_${process_id}_${pruning_amount}_greedy_cost/* ${aid}_${seed}_${process_id}_${pruning_amount}/greedy_cost/
mkdir --parents ${aid}_${seed}_${process_id}_${pruning_amount}/greedy_activity/;mv ${aid}_${seed}_${process_id}_${pruning_amount}_greedy_activity/* ${aid}_${seed}_${process_id}_${pruning_amount}/greedy_activity/

tar -czvf ${aid}_${seed}_${process_id}_${pruning_amount}.tar.gz ${aid}_${seed}_${process_id}_${pruning_amount}/