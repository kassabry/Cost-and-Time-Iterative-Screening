#! /bin/bash


cluster_id=$1
process_id=$2
seed=$3
aid=$4
full_aid=$5
pruning_amount=$6


mkdir ${aid}_${seed}_${process_id}_${pruning_amount}/
#mkdir output/

python start_node.py --output ${aid}_${seed}_${process_id}_${pruning_amount}/ --seed $seed --file $aid --cluster $cluster_id --process $process_id

tar -czvf ${aid}_${seed}_${process_id}_${pruning_amount}.tar.gz ${aid}_${seed}_${process_id}_${pruning_amount}/