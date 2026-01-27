#! /bin/bash


seed=$2
aid=$1

# Extract checkpoint directory

# if [ -f ${aid}_${seed}_${process_id}_bandit.tar.gz ]; then
#     tar -xzf ${aid}_${seed}_${process_id}_bandit.tar.gz
# fi
#mkdir -p ${aid}_${seed}_${process_id}_bandit/

tar -xvf Alien.tar.gz
cd Alien/


python  run_alien.py --filename ../${aid}.csv --output_directory ${aid}_${seed} --training_data ../FDA_${aid}.csv \
                --seed ${seed} --budget 100000 --target_column PUBCHEM_ACTIVITY_OUTCOME --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES

python_exit_code="$?"

if [[ "$python_exit_code" == "1" ]]; then
    echo "Encountered unexpected error"
    #tar -cvzf ${aid}_${seed}.tar.gz ${aid}_${seed}/
    exit 1
else
    echo "Finished executing successfully"
    tar -cvzf ${aid}_${seed}.tar.gz ${aid}_${seed}/
    exit 0
fi
