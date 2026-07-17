from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint

def get_callbacks(checkpoint_path='model_best.keras'):
    return [
        ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=0.0001),
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
        ModelCheckpoint(checkpoint_path, save_best_only=True)
    ]