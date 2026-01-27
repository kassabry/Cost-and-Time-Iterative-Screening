#! /bin/bash

cluster_id=5
process_id=12
seed=2878788
aid=881
full_aid=


#mkdir job_${cluster_id}_${process_id}/
#mkdir output/

#python start_node.py --output job_${cluster_id}_${process_id}/ --seed $seed --file $aid --cluster $cluster_id --process $process_id

#python  main.py --filename ../data/assays_wo_fda/AID_881.csv --output_directory job_${cluster_id}_${process_id}/ --num_samples 2500 --num_pos_samples 1.0 --training_data ../data/fda/FDA_AID_881.csv --num_clusters 10 --seed ${seed} --budget 1000 --bo_points 20 --target_column Keck_Pria_AS_Retest --job_id ${cluster_id} --process_id ${process_id} --stage2 bandit

#python  main.py --filename ../data/price_merged.csv --output_directory job_${cluster_id}_${process_id}/ --num_samples 2500 --num_pos_samples 1.0 --num_clusters 10 --seed ${seed} --budget 1000 --bo_points 20 --target_column Keck_Pria_AS_Retest --job_id ${cluster_id} --process_id ${process_id} --stage2 random

#python  main.py --filename ../data/price_merged.csv --output_directory job_${cluster_id}_${process_id}/ --num_samples 2500 --num_pos_samples 1.0 --num_clusters 10 --seed ${seed} --budget 1000 --bo_points 20 --target_column Keck_Pria_AS_Retest --job_id ${cluster_id} --process_id ${process_id} --stage2 knapsack

#python plot_main.py --directory job_${cluster_id}_${process_id} --target Keck_Pria_AS_Retest --random True --knapsack True --bandit True

#python plot_main.py --directory 115_2818_0 --target PUBCHEM_ACTIVITY_OUTCOME --random False --knapsack False --bandit False --budget_aware False

#python  main.py --filename ../data/price_merged.csv --output_directory job_5_5/ --num_samples 2500 --num_pos_samples 1.0 --num_clusters 10 --seed 2878788 --budget 1000 --bo_points 20 --target_column Keck_Pria_AS_Retest --job_id 5 --process_id 5 --stage2 knapsack

python  run_pipeline.py --mode full --filename ../data/assays_wo_fda/AID_881.csv --output_directory 115_2818_0 --training_data ../data/fda/FDA_AID_881.csv --num_samples 2500 --num_pos_samples 1.0 --num_clusters 10 --seed 2818 --budget 10000 --bo_points 100 --target_column PUBCHEM_ACTIVITY_OUTCOME --job_id 5 --process_id 0 --stage2 bandit --checkpoint_dir checkpoints_115_2818_0_bandit/ --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES
python  run_pipeline.py --mode full --filename ../data/assays_wo_fda/AID_881.csv --output_directory 115_2818_0 --training_data ../data/fda/FDA_AID_881.csv --num_samples 2500 --num_pos_samples 1.0 --num_clusters 10 --seed 2818 --budget 10000 --bo_points 100 --target_column PUBCHEM_ACTIVITY_OUTCOME --job_id 5 --process_id 0 --stage2 knapsack --checkpoint_dir checkpoints_115_2818_0_knapsack/ --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES
python  run_pipeline.py --mode full --filename ../data/assays_wo_fda/AID_881.csv --output_directory 115_2818_0 --training_data ../data/fda/FDA_AID_881.csv --num_samples 2500 --num_pos_samples 1.0 --num_clusters 10 --seed 2818 --budget None --bo_points 100 --target_column PUBCHEM_ACTIVITY_OUTCOME --job_id 5 --process_id 0 --stage2 bandit --checkpoint_dir checkpoints_115_2818_0_bandit_unaware/ --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES --budget_aware False --end_iteration 3
python  run_pipeline.py --mode full --filename ../data/assays_wo_fda/AID_881.csv --output_directory 115_2818_0 --training_data ../data/fda/FDA_AID_881.csv --num_samples 2500 --num_pos_samples 1.0 --num_clusters 10 --seed 2818 --budget 10000 --bo_points 100 --target_column PUBCHEM_ACTIVITY_OUTCOME --job_id 5 --process_id 0 --stage2 random --checkpoint_dir checkpoints_115_2818_0_random/ --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES

python  run_pipeline.py --mode full --filename ../../data/assays_wo_fda/AID_1671194.csv --output_directory 1671194_2818_0 --training_data ../data/fda/FDA_AID_1671194.csv --num_samples 1.0 --num_pos_samples 1.0 --num_clusters 100 --seed 2818 --budget 10000 --bo_points 250 --target_column PUBCHEM_ACTIVITY_OUTCOME --job_id 5 --process_id 0 --stage2 greedy_cost --checkpoint_dir checkpoints_1671194_2818_0_greedy_cost/ --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES --pruning_amount 5000
python  run_pipeline.py --mode full --filename ../data/assays_wo_fda/AID_881.csv --output_directory 115_2818_0 --training_data ../data/fda/FDA_AID_881.csv --num_samples 2500 --num_pos_samples 1.0 --num_clusters 10 --seed 2818 --budget 10000 --bo_points 100 --target_column PUBCHEM_ACTIVITY_OUTCOME --job_id 5 --process_id 0 --stage2 greedy_activity --checkpoint_dir checkpoints_115_2818_0_greedy_activity/ --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES

python  run_pipeline.py --mode full --filename ../../data/assays_wo_fda/AID_1454.csv --output_directory 1454_2818_0 --training_data ../../data/fda/FDA_AID_1454.csv --num_samples 2500 --num_pos_samples 1.0 --num_clusters 10 --seed 2818 --budget 10000 --bo_points 250 --target_column PUBCHEM_ACTIVITY_OUTCOME --stage2 knapsack --checkpoint_dir checkpoints_1454_2818_0_knapsack/ --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES --oversample 500 --random_oversample 500
python  run_pipeline.py --mode full --filename ../data/assays_wo_fda/AID_2417.csv --output_directory 2417_2818_0 --training_data ../data/fda/FDA_AID_2417.csv --num_samples 2500 --num_pos_samples 1.0 --num_clusters 10 --seed 2818 --budget 10000 --bo_points 250 --target_column PUBCHEM_ACTIVITY_OUTCOME --job_id 5 --process_id 0 --stage2 bandit --checkpoint_dir checkpoints_2417_2818_0_bandit/ --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES --pruning True --pruning_amount 5000
python  run_pipeline.py --mode full --filename ../data/assays_wo_fda/AID_1745857.csv --output_directory 1745857_2818_0 --training_data ../data/fda/FDA_AID_1745857.csv --num_samples 2500 --num_pos_samples 1.0 --num_clusters 100 --seed 2818 --budget 10000 --bo_points 250 --target_column PUBCHEM_ACTIVITY_OUTCOME --job_id 5 --process_id 0 --stage2 bandit --checkpoint_dir checkpoints_1745857_2818_0_bandit/ --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES


python plot_main.py --directory 115_2818_0 --target PUBCHEM_ACTIVITY_OUTCOME --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES --random False --knapsack True --bandit True --budget_unaware True --greedy_cost True --greedy_activity True
python plot_main.py --directory ../first_run_outputs/five_of_six/AID_1671188_9982925_0 --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES --target PUBCHEM_ACTIVITY_OUTCOME --random True --knapsack True --bandit True --budget_unaware True --greedy_cost False --greedy_activity True

python  run_pipeline.py --mode full --filename ../data/assays_wo_fda/AID_881.csv --output_directory 881_2878788_0 --training_data ../data/fda/FDA_AID_881.csv --num_samples 2500 --num_pos_samples 1.0 --num_clusters 10 --seed 2878788 --budget None --bo_points 20 --target_column PUBCHEM_ACTIVITY_OUTCOME --job_id 50 --process_id 0 --stage2 bandit --checkpoint_dir checkpoints_881_2878788_0_bandit_unaware/ --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES --budget_aware False --end_iteration 5
