#! /bin/bash

cluster_id=$1
process_id=$2

cd code/

python  run_pipeline.py --mode full --filename AID_881.csv --output_directory AID_881_2818 \
                        --training_data FDA_AID_881.csv --num_samples 1.0 --num_pos_samples 1.0 \
                        --seed 2818 --budget 100000 --bo_points 250 --target_column PUBCHEM_ACTIVITY_OUTCOME --stage2 knapsack \
                        --checkpoint_dir checkpoints_881_2818_knapsack/ --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES --activity_predictor chemprop \
                        --iteration_cost_type varied


python_exit_code="$?"


if [[ "$python_exit_code" == "1" ]]; then
    echo "Encountered unexpected error"
    #tar -cvzf ${aid}_${seed}.tar.gz ${aid}_${seed}/
    exit 1
else
    echo "Finished executing successfully"
    tar -cvzf AID_881_2818_knapsack.tar.gz AID_881_2818_knapsack/
    #mv AID_881_2818_knapsack.tar.gz ../
    exit 0
fi