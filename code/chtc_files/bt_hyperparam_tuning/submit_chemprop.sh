#! /bin/bash

cluster_id=$1
process_id=$2
aid=$3
seed=$4

mkdir ${aid}_${seed}_chemprop/

python activity_predictor_hyperparam_tuning.py --predictor chemprop --filename ${aid}.csv \
        --output ${aid}_${seed}_chemprop/ --trials 300 --seed ${seed}

python_exit_code="$?"

mv *.csv ${aid}_${seed}_chemprop/

if [[ "$python_exit_code" == "85" ]]; then 
    echo "Checkpointing successfully"
    #tar -cvzf ${aid}_${seed}_checked_chemprop.tar.gz ${aid}_${seed}_chemprop/
    exit 85
elif [[ "$python_exit_code" == "1" ]]; then
    echo "Encountered unexpected error"
    tar -cvzf ${aid}_${seed}_failed_chemprop.tar.gz ${aid}_${seed}_chemprop/
    exit 1
else
    echo "Finished executing successfully"
    tar -cvzf ${aid}_${seed}_chemprop.tar.gz ${aid}_${seed}_chemprop/
    exit 0
fi