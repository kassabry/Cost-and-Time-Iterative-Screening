#! /bin/bash

# export HOME=$PWD
# MINICONDA_PATH="{$HOME}/miniconda3/"
# if [ ! -d "$MINICONDA_PATH" ]; then

#     wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh
#     sh miniconda.sh -b -u -p $HOME/miniconda3
#     rm miniconda.sh
#     export PATH=$HOME/miniconda3/bin:$PATH
# fi

# source $HOME/miniconda3/etc/profile.d/conda.sh
# hash -r
# conda config --set always_yes yes --set changeps1 no
# ## Getting rid of the ToS problems
# conda install conda-anaconda-ToS
# conda config --set plugins.auto_accept_tos yes
# conda tos accept

# conda install -n base conda-libmamba-solver
# conda config --set solver libmamba

# ENV_NAME="discreteBO"
# if ! conda env list 2>/dev/null | awk '{print $1}' | grep -Fxq "$ENV_NAME"; then

#     conda env create -f environment.yml -q
    
# fi
# # Install packages specified in the environment file
# conda activate discreteBO

cluster_id=$1
process_id=$2
seed=$3
aid=$4
full_aid=$5


#mkdir ${aid}_${seed}_${cluster_id}_${process_id}/
#mkdir output/
if [ -f ${aid}_${seed}_${process_id}_random.tar.gz ]; then
    tar -xzvf ${aid}_${seed}_${process_id}_random.tar.gz
fi
if [ -f ${aid}_${seed}_${process_id}_knapsack.tar.gz ]; then
    tar -xzvf ${aid}_${seed}_${process_id}_knapsack.tar.gz
fi
if [ -f ${aid}_${seed}_${process_id}_bandit.tar.gz ]; then
    tar -xzvf ${aid}_${seed}_${process_id}_bandit.tar.gz 
fi
if [ -f ${aid}_${seed}_${process_id}_bandit_unaware.tar.gz ]; then
    tar -xzvf ${aid}_${seed}_${process_id}_bandit_unaware.tar.gz 
fi
if [ -f ${aid}_${seed}_${process_id}_greedy_cost.tar.gz ]; then
    tar -xzvf ${aid}_${seed}_${process_id}_greedy_cost.tar.gz 
fi
if [ -f ${aid}_${seed}_${process_id}_greedy_activity.tar.gz ]; then
    tar -xzvf ${aid}_${seed}_${process_id}_greedy_activity.tar.gz 
fi

mkdir ${aid}_${seed}_${process_id}/

#python plot_main.py --directory ${aid}_${seed}_${process_id} --smiles_column SMILES --target Keck_Pria_AS_Retest --random True --knapsack True --bandit True --budget_aware False

python plot_main.py --directory ${aid}_${seed}_${process_id} --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES --target PUBCHEM_ACTIVITY_OUTCOME \
                    --random True --knapsack True --bandit True --budget_unaware True --greedy_cost True --greedy_activity True

# python plot_main.py --directory ${aid}_${seed}_${process_id} --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES --target PUBCHEM_ACTIVITY_OUTCOME \
#                     --random False --knapsack False --bandit False --budget_unaware False --greedy_cost True --greedy_activity False

mkdir --parents ${aid}_${seed}_${process_id}/random/; mv ${aid}_${seed}_${process_id}_random/* ${aid}_${seed}_${process_id}/random/
mkdir --parents ${aid}_${seed}_${process_id}/knapsack/;mv ${aid}_${seed}_${process_id}_knapsack/* ${aid}_${seed}_${process_id}/knapsack/
mkdir --parents ${aid}_${seed}_${process_id}/bandit/;mv ${aid}_${seed}_${process_id}_bandit/* ${aid}_${seed}_${process_id}/bandit/
mkdir --parents ${aid}_${seed}_${process_id}/bandit_unaware/;mv ${aid}_${seed}_${process_id}_bandit_unaware/* ${aid}_${seed}_${process_id}/bandit_unaware/
mkdir --parents ${aid}_${seed}_${process_id}/greedy_cost/;mv ${aid}_${seed}_${process_id}_greedy_cost/* ${aid}_${seed}_${process_id}/greedy_cost/
mkdir --parents ${aid}_${seed}_${process_id}/greedy_activity/;mv ${aid}_${seed}_${process_id}_greedy_activity/* ${aid}_${seed}_${process_id}/greedy_activity/

tar -czvf ${aid}_${seed}_${process_id}.tar.gz ${aid}_${seed}_${process_id}/