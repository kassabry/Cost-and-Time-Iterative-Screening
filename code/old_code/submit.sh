#! /bin/bash

export HOME=$PWD
wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh
sh miniconda.sh -b -p $HOME/miniconda3
rm miniconda.sh
export PATH=$HOME/miniconda3/bin:$PATH

source $HOME/miniconda3/etc/profile.d/conda.sh
hash -r
conda config --set always_yes yes --set changeps1 no
## Getting rid of the ToS problems
conda install conda-anaconda-ToS
conda config --set plugins.auto_accept_tos yes
conda tos accept

conda install -n base conda-libmamba-solver
conda config --set solver libmamba

# Install packages specified in the environment file
conda env create -f environment.yml

conda activate discreteBO
conda list

cluster_id=$1
process_id=$2

# Extract checkpoint directory
if [ -f checkpoints_$(cluster_id)_$(process_id).tar.gz ]; then
    tar -xzf checkpoints_$(cluster_id)_$(process_id).tar.gz
fi
if [ ! -f checkpoints_${cluster_id}_${process_id}.tar.gz ]; then
    mkdir checkpoints_${cluster_id}_${process_id}/
    #tar -czf checkpoints_$cluster_id_$process_id.tar.gz checkpoints_$cluster_id_$process_id
fi

mkdir job_${cluster_id}_${process_id}/
mkdir output/
#python main.py --filename ../data/price_merged.csv --output_directory output --num_samples 0.25 --num_pos_samples 1.0 --num_clusters 100 --seed random --budget 50000 --iterations 5 --bo_points 150 --target_column Keck_Pria_AS_Retest --process_id 3 --job_id 3

# python main.py --filename price_merged.csv --output_directory output --num_samples 1.0 --num_pos_samples 1.0 --num_clusters 100 \
#                 --seed random --budget 100000 --iterations 2 --bo_points 250 --target_column Keck_Pria_AS_Retest \
#                 --process_id $process_id --job_id $cluster_id

python main.py --filename price_merged.csv --output_directory output --num_samples 5000 --num_pos_samples 1.0 --num_clusters 10 \
                --seed random --budget 10000 --iterations 3 --bo_points 150 --target_column Keck_Pria_AS_Retest \
                --process_id $process_id --job_id $cluster_id


## Move resulting files into an overarching folder --- debating whether to delete the checkpoints folder after runtime (but it does have some files the output does not)
mv output/ job_${cluster_id}_${process_id}/
mv checkpoints_${cluster_id}_${process_id}/ job_${cluster_id}_${process_id}/

tar -czvf job_${cluster_id}_${process_id}.tar.gz job_${cluster_id}_${process_id}/

#tar -czvf output_${cluster_id}_${process_id}.tar.gz output
#tar -czf checkpoints_${cluster_id}_${process_id}.tar.gz checkpoints_${cluster_id}_${process_id}