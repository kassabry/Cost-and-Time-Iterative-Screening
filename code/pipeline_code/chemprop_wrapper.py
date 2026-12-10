import numpy as np
import torch
import pandas as pd
from sklearn.model_selection import train_test_split
import lightning as pl
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
import logging
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)

from chemprop import data, featurizers, models, nn
from chemprop.data import (
    MoleculeDatapoint,
    MoleculeDataset,
    build_dataloader,
    make_split_indices,
    split_data_by_indices,
)
from chemprop.nn import (
    BondMessagePassing,
    MeanAggregation,
    RegressionFFN,
    BinaryClassificationFFN,
    MveFFN,
)
from chemprop.nn.transforms import UnscaleTransform
from chemprop.models import MPNN

'''Wrapper for using Chemprop within the pipeline'''

class ChempropObject:

    def __init__(self,
                 smiles_column, 
                 target_column, 
                 random_seed,
                 max_epochs = 50, 
                 model = None, 
                 progress_bar = False):
        
        self.smiles_column = smiles_column
        self.target_column = target_column

        self.seed = random_seed
        self.progress_bar = progress_bar

        self.featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()
        if(model == None):
            self.model = self.intialize_model()
        else:
            self.update_model(model=model)
            
        self.trainer = self.initialize_trainer(max_epochs=max_epochs)

    def prepare_data(self, data):
        '''Prepare the data in a way that Chemprop wants'''
        targets = data[self.target_column].values.reshape(-1, 1)

        data_points = [MoleculeDatapoint.from_smi(smi, y) for smi, y in zip(data[self.smiles_column].values, 
                                                                            targets)]
        
        train_dataset = MoleculeDataset(data_points, featurizer=self.featurizer)

        # Don't normalize for classification
        # train_loader = build_dataloader(
        #     train_dset, 
        #     batch_size=64, 
        #     shuffle=True, 
        #     num_workers=0,
        #     class_balance=True,
        # )

        # train_data = [dataset.data[i] for i in train_indices[0]]
        # val_data = [dataset.data[i] for i in val_indices[0]]

        # train_dataset = MoleculeDataset(train_data, featurizer=self.featurizer)
        # val_dataset = MoleculeDataset(val_data, featurizer=self.featurizer)

        return train_dataset
    
    def create_dataloader(self, dataset, batch_size=64, shuffle=True):
        ''' Creates a data loader for the Chemprop algorithm'''
        # Batch Size = 64 is default 
        # Num_workers = 0 is default

        return build_dataloader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0, class_balance=True)

    def intialize_model(self):
        '''Create the MPNN for Chemprop -- based on the paper in Chemprop v2'''
        
        mp = BondMessagePassing(
            d_h=300,           # Hidden dimension (default 300)
            depth=3,           # Message passing steps (default 3 in v2, was 3 in v1 too)
            dropout=0.0,       # Dropout (default 0.0 - removed between MPNN and FFN in v2)
            activation='relu', # Activation function (default ReLU)
        )

        agg = MeanAggregation()

        ffn = BinaryClassificationFFN(
            n_tasks=1,
            hidden_dim=300,
            n_layers=2,
            dropout=0.1,
        )

        model = MPNN(
            message_passing=mp,
            agg=agg,
            predictor=ffn,
            batch_norm=True,       # Batch norm after aggregation (default True in v2)
            warmup_epochs=2,       # LR warmup epochs (default 2)
            init_lr=1e-4,          # Initial learning rate (default 0.0001)
            max_lr=1e-3,           # Maximum learning rate (default 0.001)
            final_lr=1e-4,         # Final learning rate (default 0.0001)
        )

        return model
    

    def update_model(self, model):
        '''Update the model with new hyperparameters'''
        # mp = model['mp']
        # agg = model['agg']
        # ffn = model['ffn']

        self.model = model


    def initialize_trainer(self, max_epochs=50):
        ''' Initialize the model logger '''

        trainer = pl.Trainer(
            logger=False,
            enable_progress_bar=self.progress_bar,
            accelerator="auto",  # auto-detect GPU
            devices=1,
            max_epochs=max_epochs,
            callbacks=[
                ModelCheckpoint(
                    dirpath='checkpoints',
                    filename='chemprop-{epoch:02d}-{train_loss_epoch:.4f}',
                    save_top_k=1,
                    monitor='train_loss_epoch',
                    mode='min',
                ),
            ],
        )

        return trainer
    
    def train_model(self, dataset, batch_size = 64):

        print('Preparing Data. ')
        training_data = self.prepare_data(data=dataset)
        print('Creating the Dataloader. ')
        training_loader = self.create_dataloader(dataset=training_data, batch_size=batch_size)
        #val_loader = self.create_dataloader(dataset=val_data, shuffle=False)
        print('Fitting the trainer. ')
        self.trainer.fit(self.model, training_loader)

    def predict(self, dataset):
        ''' Predict the values for the new dataset passed in '''

        np.random.seed(self.seed)

        test_datapoints = [MoleculeDatapoint.from_smi(smi) for smi in dataset[self.smiles_column].values]
        test_dset = MoleculeDataset(test_datapoints, featurizer=self.featurizer)
        test_loader = build_dataloader(test_dset, batch_size=64, shuffle=False, num_workers=0)

        with torch.inference_mode():
            pred_trainer = pl.Trainer(
                logger=False,
                enable_progress_bar=self.progress_bar,
                accelerator="auto",
                devices=1,
            )
            predictions = pred_trainer.predict(self.model, test_loader)

        # Concatenate batch predictions
        predictions = torch.cat(predictions, dim=0).numpy()

        return predictions
    
    def predict_row(self, row):
        ''' Predict the values for the new dataset passed in '''

        np.random.seed(self.seed)

        data_point = [MoleculeDatapoint.from_smi(row[self.smiles_column])]
        test_dset = MoleculeDataset(data_point, featurizer=self.featurizer)
        test_loader = build_dataloader(test_dset, batch_size=64, shuffle=False, num_workers=0)

        with torch.inference_mode():
            pred_trainer = pl.Trainer(
                logger=False,
                enable_progress_bar=self.progress_bar,
                accelerator="auto",
                devices=1,
            )
            predictions = pred_trainer.predict(self.model, test_loader)

        # Concatenate batch predictions
        predictions = torch.cat(predictions, dim=0).numpy()
        ## Predictions returns as a [[preds]] hence the [0][0]
        return predictions[0][0]
    
    def retrain(self, dataset):
        ''' Update the model and retrain with new dataset'''
        self.train_model(dataset=dataset)
