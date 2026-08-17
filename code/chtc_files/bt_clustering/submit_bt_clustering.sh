#! /bin/bash

cluster_id=$1
process_id=$2
aid=$3


python bt_cluster_aids.py  --filename ${aid}.csv --training_file FDA_${aid}.csv

python_exit_code="$?"

if [[ "$python_exit_code" == "1" ]]; then
    echo "Encountered unexpected error"
    #tar -cvzf ${aid}_${seed}.tar.gz ${aid}_${seed}/
    exit 1
else
    echo "Finished executing successfully"
    tar -cvzf bt_clusters_${aid}.tar.gz bt_clusters_${aid}/
    exit 0
fi