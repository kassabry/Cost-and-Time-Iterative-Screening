#! /bin/bash

cluster_id=$1
process_id=$2
aid=$3
seed=$4

mkdir ${aid}_${seed}_rf/

python activity_predictor_hyperparam_tuning.py --predictor rf --filename ${aid}.csv \
        --output ${aid}_${seed}_rf/ --trials 300 --seed ${seed}

python_exit_code="$?"

mv *.csv ${aid}_${seed}_rf/

if [[ "$python_exit_code" == "85" ]]; then 
    echo "Checkpointing successfully"
    #tar -cvzf ${aid}_${seed}_checked_chemprop.tar.gz ${aid}_${seed}_chemprop/
    exit 85
elif [[ "$python_exit_code" == "1" ]]; then
    echo "Encountered unexpected error"
    tar -cvzf ${aid}_${seed}_failed_rf.tar.gz ${aid}_${seed}_rf/
    exit 1
else
    echo "Finished executing successfully"
    tar -cvzf ${aid}_${seed}_rf.tar.gz ${aid}_${seed}_rf/
    exit 0
fi
