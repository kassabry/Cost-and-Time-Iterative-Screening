#! /bin/bash

cluster_id=$1
process_id=$2
seed=$3
aid=$4
full_aid=$5
oversample=$6


#mkdir ${aid}_${seed}_${cluster_id}_${process_id}/
#mkdir output/
if [ -f ${aid}_${seed}_${process_id}_${oversample}_random.tar.gz ]; then
    tar -xzvf ${aid}_${seed}_${process_id}_${oversample}_random.tar.gz
fi
if [ -f ${aid}_${seed}_${process_id}_${oversample}_knapsack.tar.gz ]; then
    tar -xzvf ${aid}_${seed}_${process_id}_${oversample}_knapsack.tar.gz
fi
if [ -f ${aid}_${seed}_${process_id}_${oversample}_bandit.tar.gz ]; then
    tar -xzvf ${aid}_${seed}_${process_id}_${oversample}_bandit.tar.gz 
fi
if [ -f ${aid}_${seed}_${process_id}_${oversample}_bandit_unaware.tar.gz ]; then
    tar -xzvf ${aid}_${seed}_${process_id}_${oversample}_bandit_unaware.tar.gz 
fi
if [ -f ${aid}_${seed}_${process_id}_${oversample}_greedy_cost.tar.gz ]; then
    tar -xzvf ${aid}_${seed}_${process_id}_${oversample}_greedy_cost.tar.gz 
fi
if [ -f ${aid}_${seed}_${process_id}_${oversample}_greedy_activity.tar.gz ]; then
    tar -xzvf ${aid}_${seed}_${process_id}_${oversample}_greedy_activity.tar.gz 
fi

mkdir ${aid}_${seed}_${process_id}_${oversample}/

#python plot_main.py --directory ${aid}_${seed}_${process_id} --smiles_column SMILES --target Keck_Pria_AS_Retest --random True --knapsack True --bandit True --budget_aware False

python plot_main.py --directory ${aid}_${seed}_${process_id}_${oversample} --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES --target PUBCHEM_ACTIVITY_OUTCOME \
                    --random True --knapsack True --bandit True --budget_unaware True --greedy_cost True --greedy_activity True

# python plot_main.py --directory ${aid}_${seed}_${process_id} --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES --target PUBCHEM_ACTIVITY_OUTCOME \
#                     --random False --knapsack False --bandit False --budget_unaware False --greedy_cost True --greedy_activity False

mkdir --parents ${aid}_${seed}_${process_id}_${oversample}/random/; mv ${aid}_${seed}_${process_id}_${oversample}_random/* ${aid}_${seed}_${process_id}/random/
mkdir --parents ${aid}_${seed}_${process_id}_${oversample}/knapsack/;mv ${aid}_${seed}_${process_id}_${oversample}_knapsack/* ${aid}_${seed}_${process_id}/knapsack/
mkdir --parents ${aid}_${seed}_${process_id}_${oversample}/bandit/;mv ${aid}_${seed}_${process_id}_${oversample}_bandit/* ${aid}_${seed}_${process_id}/bandit/
mkdir --parents ${aid}_${seed}_${process_id}_${oversample}/bandit_unaware/;mv ${aid}_${seed}_${process_id}_${oversample}_bandit_unaware/* ${aid}_${seed}_${process_id}/bandit_unaware/
mkdir --parents ${aid}_${seed}_${process_id}_${oversample}/greedy_cost/;mv ${aid}_${seed}_${process_id}_${oversample}_greedy_cost/* ${aid}_${seed}_${process_id}/greedy_cost/
mkdir --parents ${aid}_${seed}_${process_id}_${oversample}/greedy_activity/;mv ${aid}_${seed}_${process_id}_${oversample}_greedy_activity/* ${aid}_${seed}_${process_id}/greedy_activity/

tar -czvf ${aid}_${seed}_${process_id}_${oversample}.tar.gz ${aid}_${seed}_${process_id}_${oversample}/