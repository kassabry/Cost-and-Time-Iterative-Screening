#! /bin/bash


seed=$2
aid=$1

# Extract checkpoint directory

mkdir -p ${aid}_${seed}/

tar -xvf Alien.tar.gz
cd Alien/

python  run_alien.py --filename ../${aid}.csv --output_directory ${aid}_${seed}/ --training_data ../FDA_${aid}.csv \
                --seed ${seed} --budget 100000 --target_name PUBCHEM_ACTIVITY_OUTCOME --smiles_column PUBCHEM_EXT_DATASOURCE_SMILES

python_exit_code="$?"

tar -cvzf ${aid}_${seed}.tar.gz ${aid}_${seed}/

mv ${aid}_${seed}.tar.gz ../

#if [[ "$python_exit_code" == "1" ]]; then
#    echo "Encountered unexpected error"
#    #tar -cvzf ${aid}_${seed}.tar.gz ${aid}_${seed}/
#    exit 1
#else
#    echo "Finished executing successfully"
#    tar -cvzf ${aid}_${seed}.tar.gz ${aid}_${seed}/
#    exit 0
#fi
