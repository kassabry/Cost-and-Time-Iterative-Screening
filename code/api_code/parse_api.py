import pandas as pd
import numpy as np
import json
import ast
import argparse
from parse_api_utils import parse_api, parse_bad_responses

### TO RUN:
### python parse_api.py --filename FILENAME --outfile OUTFILE 

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--filename', action='store',  dest='filename', required=True)
    parser.add_argument('--original_file', action='store', dest='original', required=True) ## Used for the file passed through the API's to keep original SMILES
    parser.add_argument('--outfile', action='store', dest='outfile', required=True)
    parser.add_argument('--failed_outfile', action='store', dest='failed', required=True)

    given_args = parser.parse_args()
    filename = str(given_args.filename)
    outfile = str(given_args.outfile)
    failed = str(given_args.failed)
    original = str(given_args.original)
    
    #print("In the parsing code")
    
    response_df, bad_responses = parse_api(filename)
    response_df.to_csv(outfile, index=False)
    
    #print("Ran the parsing code")
    
    bad_response_df = parse_bad_responses(original, bad_responses)
    bad_response_df.to_csv(failed, index=False)
 
    
    
    
