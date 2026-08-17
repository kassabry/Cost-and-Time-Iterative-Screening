#! /bin/bash

cluster_id=$1
process_id=$2
seed=$3
aid=$4
full_aid=$5

# Extract checkpoint directory
if [ -f checkpoints_${aid}_${seed}_${process_id}_greedy_cost.tar.gz ]; then
    tar -xzf checkpoints_${aid}_${seed}_${process_id}_greedy_cost.tar.gz

else
    mkdir checkpoints_${aid}_${seed}_${process_id}_greedy_cost/
    #tar -czf checkpoints_$cluster_id_$process_id.tar.gz checkpoints_$cluster_id_$process_id
fi

if [ -f ${aid}_${seed}_${process_id}_greedy_cost.tar.gz ]; then
    tar -xzf ${aid}_${seed}_${process_id}_greedy_cost.tar.gz
fi
mkdir -p ${aid}_${seed}_${process_id}_greedy_cost/


python  run_pipeline.py --mode full --filename ${full_aid} --output_directory ${aid}_${seed}_${process_id}/ \
                        --training_data FDA_${full_aid} --num_samples 1.0 --num_pos_samples 1.0 \
                        --seed ${seed} --budget 100000 --bo_points 250 --target_column PUBCHEM_ACTIVITY_OUTCOME --stage2 greedy_cost \
                        --checkpoint_dir checkpoints_${aid}_${seed}_${process_id}_greedy_cost/ --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES --activity_predictor forest \
                        --iteration_cost_type uniform

python_exit_code="$?"

if [[ "$python_exit_code" == "85" ]]; then 
    echo "Checkpointing successfully"
    tar -cvzf checkpoints_${aid}_${seed}_${process_id}_greedy_cost.tar.gz checkpoints_${aid}_${seed}_${process_id}_greedy_cost/
    #tar -czvf ${aid}_${seed}_${process_id}_greedy_cost.tar.gz ${aid}_${seed}_${process_id}_greedy_cost/
    exit 85
elif [[ "$python_exit_code" == "1" ]]; then
    echo "Encountered unexpected error"
    #tar -cvzf checkpoints_${aid}_${seed}_${process_id}_greedy_cost.tar.gz checkpoints_${aid}_${seed}_${process_id}_greedy_cost/
    #tar -czvf ${aid}_${seed}_${process_id}_greedy_cost.tar.gz ${aid}_${seed}_${process_id}_greedy_cost/
    exit 1
else
    echo "Finished executing successfully"
    #rm checkpoints_${aid}_${seed}_${process_id}_greedy_cost.tar.gz
    #tar -cvzf checkpoints_${aid}_${seed}_${process_id}_greedy_cost.tar.gz checkpoints_${aid}_${seed}_${process_id}_greedy_cost/
    tar -czvf ${aid}_${seed}_${process_id}_greedy_cost.tar.gz ${aid}_${seed}_${process_id}_greedy_cost/
    exit 0
fi
## Move resulting files into an overarching folder --- debating whether to delete the checkpoints folder after runtime (but it does have some files the output does not)
#mv checkpoints_${seed}_${cluster_id}_${process_id}/ ${aid}_${seed}_${cluster_id}_${process_id}/
# if [ -f checkpoints_${aid}_${seed}_${process_id}_greedy_cost.tar.gz ]; then
#     tar -czvf checkpoints_${aid}_${seed}_${process_id}_greedy_cost.tar.gz
# fi

# tar -czvf ${aid}_${seed}_${process_id}_greedy_cost.tar.gz ${aid}_${seed}_${process_id}_greedy_cost/

#tar -czvf output_${cluster_id}_${process_id}.tar.gz output
#tar -czf checkpoints_${cluster_id}_${process_id}.tar.gz checkpoints_${cluster_id}_${process_id}
