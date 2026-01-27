#! /bin/bash


cluster_id=$1
process_id=$2
seed=$4
aid=$3

# Extract checkpoint directory
python knapsack_limit_testing.py --filename ${aid}.csv --training_data FDA_${aid}.csv \
                --num_clusters 100 --seed ${seed} --target_column PUBCHEM_ACTIVITY_OUTCOME --checkpoint_dir ${aid}_${seed}/ \
                --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES 

python_exit_code="$?"

if [[ "$python_exit_code" == "1" ]]; then

    echo "Encountered unexpected error"
    tar -cvzf ${aid}_${seed}.tar.gz ${aid}_${seed}/
    #tar -czvf ${aid}_${seed}_${process_id}_knapsack.tar.gz ${aid}_${seed}_${process_id}_knapsack/
    exit 1

else

    echo "Finished executing successfully"
    #rm checkpoints_${aid}_${seed}_${process_id}_knapsack.tar.gz
    #tar -cvzf checkpoints_${aid}_${seed}_${process_id}_knapsack.tar.gz checkpoints_${aid}_${seed}_${process_id}_knapsack/
    tar -czvf ${aid}_${seed}.tar.gz ${aid}_${seed}/
    exit 0


fi
