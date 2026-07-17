import pandas as pd

def print_dataset_summary(train_df, test_df):
    """
    Prints summaries and characteristics of the datasets matching the original notebook blocks.
    """
    print(f"The training set contains {len(train_df)} examples, the test set contains {len(test_df)} examples.")
    
    print("\n--- Train Set Head ---")
    print(train_df.head(1))
    
    print("\n--- Test Set Head ---")
    print(test_df.head(1))
    
    print("\n--- Class Distribution in Training Set ---")
    print(train_df.groupby('name').agg({'img': 'count', 'class': 'max'}))

def print_image_shapes(train_df, test_df, count=4):
    """
    Prints the dimensions (height, width, channels) of the first few images.
    """
    print("\nHeight and Width of some training images:")
    for i in range(min(count, len(train_df))):
        print(train_df['img'].iloc[i].shape)
        
    print("\nHeight and Width of some test images:")
    for i in range(min(count, len(test_df))):
        print(test_df['img'].iloc[i].shape)