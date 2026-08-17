#! /bin/bash

cluster_id=$1
process_id=$2
aid=$3
seed=$4

mkdir ${aid}_${seed}_rf/

python activity_predictor_hyperparam_tuning.py --predictor rf --filename ${aid}.csv \
        --training_file FDA_${aid}.csv --output ${aid}_${seed}_rf/ --trials 250 --seed ${seed}

python_exit_code="$?"

if [[ "$python_exit_code" == "1" ]]; then
    echo "Encountered unexpected error"
    #tar -cvzf ${aid}_${seed}.tar.gz ${aid}_${seed}/
    exit 1
else
    echo "Finished executing successfully"
    tar -cvzf ${aid}_${seed}_rf.tar.gz ${aid}_${seed}_rf/
    exit 0
fi