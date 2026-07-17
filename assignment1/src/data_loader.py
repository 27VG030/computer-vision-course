import os
import cv2
import numpy as np
import pandas as pd

def load_dataset(train_csv_path, test_csv_path, train_dir, test_dir):
    """
    Loads the training and testing CSV metadata and reads the corresponding
    image numpy arrays, converting them from BGR to RGB.
    """
    train = pd.read_csv(train_csv_path, index_col=0)
    train.index = train.index.rename('id')

    test = pd.read_csv(test_csv_path, index_col=0)
    test.index = test.index.rename('id')

    train['img'] = [
        cv2.cvtColor(np.load(os.path.join(train_dir, f'train_{index}.npy'), allow_pickle=False), cv2.COLOR_BGR2RGB) 
        for index, row in train.iterrows()
    ]

    test['img'] = [
        cv2.cvtColor(np.load(os.path.join(test_dir, f'test_{index}.npy'), allow_pickle=False), cv2.COLOR_BGR2RGB) 
        for index, row in test.iterrows()
    ]
    
    return train, test