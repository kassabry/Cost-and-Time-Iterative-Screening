import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

from chemprop_wrapper import ChempropObject
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


if __name__ == '__main__':

    dataframe = pd.read_csv('../data/fda/FDA_AID_1745857.csv', header=0)

    # smiles = dataframe['PUBCHEM_EXT_DATASOURCE_SMILES'].values
    # targets = dataframe['PUBCHEM_ACTIVITY_OUTCOME'].values

    train_df, test_df = train_test_split(dataframe, test_size=0.2, random_state=42)

    
    chemprop_model = ChempropObject(smiles_column='PUBCHEM_EXT_DATASOURCE_SMILES',
                                target_column='PUBCHEM_ACTIVITY_OUTCOME',
                                random_seed=42)
    
    chemprop_model.train_model(train_df)
    chemprop_preds = chemprop_model.predict(test_df)

    y_true = test_df['PUBCHEM_ACTIVITY_OUTCOME'].values

    precison, recall, _ = precision_recall_curve(y_true, chemprop_preds)
    ap = average_precision_score(y_true, chemprop_preds)

    plt.plot(recall, precison, label=f'Chemprop (AP={ap:.2f})')
    plt.show()