import pandas as pd
import numpy as np
import json
import ast

def parse_api(filename):
    '''
    Take in a file of chemspace api responses and reutrn a parsed dataframe that includes the 
    - SMILES
    - csID
    - Vendor Data for different amounts
        -- priceUSD and priceEur
        -- Time in days for order
    
    '''
    ### Weight the csId's that that have CSSS greater than those with CSMS 
    ### And
    ### Make it clear that the CSSS is in-stock and those with CSMS are make on demand 
    
    ### The API is returning some molecules that are CSCS which is custom which shouldn't be happening since the 
    ### categories in the API request are only CSSS and CSMS -- should invesigate (could just be found an exact match 
    ### within the custom category)

    bad_str = '{"name":"Method Not Allowed","message":"Method Not Allowed. This URL can only handle the following request methods: GET.","code":0,"status":405}'

    response_df = pd.DataFrame()
    index = 0
    index_list = []

    bad_responses = []
    bad_responses_count = 0

    with open(filename) as f:
        for line in f.readlines():
            try:
                #print(line)
                #print(line.index(temp_str))
                responses = json.loads(line.replace(bad_str, ''))
                if(responses['count'] != 0):
                    #print(responses['items'][1])
                    ### Get the different csIds that are returned
                    for i in range(len(responses['items'])):
                        temp_response_df = pd.DataFrame()
                        csId = responses['items'][i]['csId']
                        smiles = responses['items'][i]['smiles']
                        ### Iterate to get all the costs for a smile string
                        for j in range(len(responses['items'][i]['offers'])):
                            temp_vendor_df = pd.DataFrame()
                            vendor_name = responses['items'][i]['offers'][j]['vendorName']
                            lead_time_days = responses['items'][i]['offers'][j]['leadTimeDays']
                            ## Could inclue purity if needed, but unsure how reliable
                            ## purity = respones['items'][i]['offers'][j]['purity']
                            for k in range(len(responses['items'][i]['offers'][j]['prices'])):

                                temp_price_df = pd.DataFrame(np.reshape(list(responses['items'][i]['offers'][j]['prices'][k].values()), 
                                                                        newshape=(1,4))) ## will need to change to just shape=() if numpy version >2.1 
                                temp_vendor_df = pd.concat([temp_vendor_df, temp_price_df])

                            ## I don't love that it is a hardcoded index for the columns
                            temp_vendor_df.columns = list(responses['items'][i]['offers'][j]['prices'][0].keys())
                            temp_vendor_df.insert(0, column='vendor', value=vendor_name)
                            temp_vendor_df.insert(1, column='time_days', value=lead_time_days)

                        temp_response_df = pd.concat([temp_response_df, temp_vendor_df])
                        temp_response_df.insert(0, column='smiles', value=smiles)
                        temp_response_df.insert(1, column='csId', value=csId)

                        ## adding the correct index for easier matching to original mols
                        [index_list.append(index) for x in range(len(temp_response_df))] 

                        response_df = pd.concat([response_df, temp_response_df])



                    index += 1
                else:
                    bad_responses.append(index)
                    bad_responses_count += 1
                    index += 1
                    continue
            except: ### Mainly to conver the weird cases where the API response was strange 
                bad_responses.append(responses)
                bad_responses_count += 1
                index += 1 
                continue




    ### Adding index_list as a column in the responses
    response_df.insert(0, column='mol_index', value=index_list)
    ### Type casting all the numerical responses to numbers for easier reads
    response_df['time_days'] = pd.to_numeric(response_df['time_days'])
    response_df['priceUsd'] = pd.to_numeric(response_df['priceUsd'])
    response_df['priceEur'] = pd.to_numeric(response_df['priceEur'])
    response_df['pack'] = pd.to_numeric(response_df['pack'])
    response_df['mol_index'] = pd.to_numeric(response_df['mol_index'])
    
    ## 
    
    return response_df, bad_responses
            
            
def parse_bad_responses(filename, bad_responses):
    '''
    Takes in the molecules that don't get parsed to save for another screening throught another API
    '''
    
    bad_response_df = pd.DataFrame()
    original_data = pd.read_csv(filename, sep=" ", header=None)
    
    for index, row in original_data.iterrows():
        if(index in bad_responses):
            bad_response_df = pd.concat([bad_response_df, row])
            
    return bad_response_df