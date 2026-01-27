#! /bin/bash

cluster_id=$1
process_id=$2
seed=$3
aid=$4
full_aid=$5
pruning_amount=$6

# Extract checkpoint directory
if [ -f checkpoints_${aid}_${seed}_${process_id}_${pruning_amount}_bandit_unaware.tar.gz ]; then
    tar -xzf checkpoints_${aid}_${seed}_${process_id}_${pruning_amount}_bandit_unaware.tar.gz

else
    mkdir checkpoints_${aid}_${seed}_${process_id}_${pruning_amount}_bandit_unaware/
    #tar -czf checkpoints_$cluster_id_$process_id.tar.gz checkpoints_$cluster_id_$process_id
fi

if [ -f ${aid}_${seed}_${process_id}_bandit_unaware.tar.gz ]; then
    tar -xzf ${aid}_${seed}_${process_id}_bandit_unaware.tar.gz
fi

mkdir -p ${aid}_${seed}_${process_id}_bandit_unaware/

#python main.py --filename ../data/price_merged.csv --output_directory output --num_samples 0.25 --num_pos_samples 1.0 --num_clusters 100 --seed random --budget 50000 --iterations 5 --bo_points 150 --target_column Keck_Pria_AS_Retest --process_id 3 --job_id 3

# python main.py --filename price_merged.csv --output_directory output --num_samples 1.0 --num_pos_samples 1.0 --num_clusters 100 \
#                 --seed random --budget 100000 --iterations 2 --bo_points 250 --target_column Keck_Pria_AS_Retest \
#                 --process_id $process_id --job_id $cluster_id

# python  main.py --filename price_merged.csv --output_directory ${aid}_${seed}_${process_id} --num_samples 2500 --num_pos_samples 1.0 --num_clusters 10 \
#                 --seed ${seed} --budget None --bo_points 20 --target_column Keck_Pria_AS_Retest \
#                 --job_id ${cluster_id} --process_id ${process_id} --stage2 bandit --checkpoint_dir checkpoints_${aid}_${seed}_${process_id}_bandit_unaware/ \
#                 --budget_aware False --end_iteration 5

# python  main.py --filename ${full_aid} --output_directory ${aid}_${seed}_${process_id} --training_data FDA_${full_aid} --num_samples 2500 --num_pos_samples 1.0 \
#                 --num_clusters 10 --seed ${seed} --budget None --bo_points 20 --target_column PUBCHEM_ACTIVITY_OUTCOME --job_id ${cluster_id} --process_id ${process_id} --stage2 bandit \
#                 --checkpoint_dir checkpoints_${aid}_${seed}_${process_id}_bandit_unaware/ --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES --budget_aware False --end_iteration 5


python  main.py --filename ${full_aid} --output_directory ${aid}_${seed}_${process_id} --training_data FDA_${full_aid} --num_samples 1.0 --num_pos_samples 1.0 \
                --num_clusters 100 --seed ${seed} --budget None --bo_points 250 --target_column PUBCHEM_ACTIVITY_OUTCOME --job_id ${cluster_id} --process_id ${process_id} --stage2 bandit \
                --checkpoint_dir checkpoints_${aid}_${seed}_${process_id}_${pruning_amount}_bandit_unaware/ --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES --budget_aware False --end_iteration 25 \
                --pruning_amount ${pruning_amount} --pruning True


python_exit_code="$?"

if [[ "$python_exit_code" == "85" ]]; then 
    echo "Checkpointing successfully"
    tar -cvzf checkpoints_${aid}_${seed}_${process_id}_${pruning_amount}_bandit_unaware.tar.gz checkpoints_${aid}_${seed}_${process_id}_${pruning_amount}_bandit_unaware/
    #tar -czvf ${aid}_${seed}_${process_id}_bandit_unaware.tar.gz ${aid}_${seed}_${process_id}_bandit_unaware/
    exit 85
elif [[ "$python_exit_code" == "1" ]]; then
    echo "Encountered unexpected error"
    tar -cvzf checkpoints_${aid}_${seed}_${process_id}_${pruning_amount}_bandit_unaware.tar.gz checkpoints_${aid}_${seed}_${process_id}_${pruning_amount}_bandit_unaware/
    #tar -czvf ${aid}_${seed}_${process_id}_bandit_unaware.tar.gz ${aid}_${seed}_${process_id}_bandit_unaware/
    exit 1
else
    echo "Finished executing successfully"
    #rm checkpoints_${aid}_${seed}_${process_id}_bandit_unaware.tar.gz
    #tar -cvzf checkpoints_${aid}_${seed}_${process_id}_bandit_unaware.tar.gz checkpoints_${aid}_${seed}_${process_id}_bandit_unaware/
    tar -czvf ${aid}_${seed}_${process_id}_bandit_unaware.tar.gz ${aid}_${seed}_${process_id}_bandit_unaware/
    exit 0
fi
## Move resulting files into an overarching folder --- debating whether to delete the checkpoints folder after runtime (but it does have some files the output does not)
#mv checkpoints_${seed}_${cluster_id}_${process_id}/ ${aid}_${seed}_${cluster_id}_${process_id}/
# if [ -f checkpoints_${aid}_${seed}_${process_id}_bandit.tar.gz ]; then
#     tar -czvf checkpoints_${aid}_${seed}_${process_id}_bandit.tar.gz
# fi

# tar -czvf ${aid}_${seed}_${process_id}_bandit.tar.gz ${aid}_${seed}_${process_id}_bandit/

#tar -czvf output_${cluster_id}_${process_id}.tar.gz output
#tar -czf checkpoints_${cluster_id}_${process_id}.tar.gz checkpoints_${cluster_id}_${process_id}