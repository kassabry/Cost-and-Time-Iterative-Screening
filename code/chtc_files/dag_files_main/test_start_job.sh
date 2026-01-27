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

# docker build -t rykassab/discrete_bo:env

# docker run --rm=true -it -v $(pwd):/ rykassab/discrete_bo:env 

cluster_id=$1
process_id=$2
seed=1
aid=881
full_aid=AID_881.csv


mkdir ${aid}_${seed}_${process_id}/
#mkdir output/

python start_node.py --output ${aid}_${seed}_${process_id}/ --seed $seed --file $aid --cluster $cluster_id --process $process_id

tar -czvf ${aid}_${seed}_${process_id}.tar.gz ${aid}_${seed}_${process_id}/