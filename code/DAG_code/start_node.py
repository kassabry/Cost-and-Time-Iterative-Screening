'''
The purpose of this code is to be the initial job for the DAG
            Random
         /         \ 
        /            \ 
Start   - - Knapsack  -  Plotting
(This)  \             /
         \           /
            Bandit          

It will generate the random seed and return the file to be used in the jobs. 

## I think it would be better if this code just logs the file and seed. That way it'll be easier to
queue from an external file while maintaing the diamond DAG setup.
'''

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import csv
import argparse
from pipeline_utils import *
import random


if __name__ == '__main__':

    ## Do I need an argparser for this?
    parser = argparse.ArgumentParser()

    parser.add_argument('--output', action='store', dest='output', required=True)
    parser.add_argument('--seed', action='store', dest='seed', required=True)
    parser.add_argument('--file', action='store', dest='file', required=True)
    parser.add_argument('--cluster', action='store', dest='cluster_id', required=True)
    parser.add_argument('--process', action='store', dest='process_id', required=True)

    given_args = parser.parse_args()
    output_dir = given_args.output
    seed = given_args.seed
    input_file = given_args.file
    cluster_id = given_args.cluster_id
    process_id = given_args.process_id

    ## Getting only the AID instead of the whole filename
    input_file = input_file.split('.')[0]

    ## Make this AID/seed based
    logs_file = '%s/%s_%s_%s_log.txt'%(output_dir, input_file, seed, cluster_id)

    with open(logs_file, 'w+') as log:
        log.write('Dataset Used: %s\n' %(input_file))
        log.write('Random Seed: %s\n'%(seed))
        log.write('CHTC Cluster ID: %s \n' %(cluster_id))
        log.write('CHTC Process ID: %s\n'%(process_id))