
"""Optional real dataset: create dataset/mask and dataset/no_mask with consented images.
Install tensorflow. This script trains a CNN, not executed in the reference demo.
"""
import tensorflow as tf
from pathlib import Path
p=Path(__file__).resolve().parents[1]/"dataset"
train=tf.keras.utils.image_dataset_from_directory(p,validation_split=.2,subset="training",seed=42,image_size=(96,96),batch_size=16)
valid=tf.keras.utils.image_dataset_from_directory(p,validation_split=.2,subset="validation",seed=42,image_size=(96,96),batch_size=16)
model=tf.keras.Sequential([tf.keras.layers.Rescaling(1./255),tf.keras.layers.Conv2D(16,3,activation="relu"),tf.keras.layers.MaxPooling2D(),tf.keras.layers.Conv2D(32,3,activation="relu"),tf.keras.layers.GlobalAveragePooling2D(),tf.keras.layers.Dense(2,activation="softmax")])
model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["accuracy"]);model.fit(train,validation_data=valid,epochs=5);model.save("mask_model.keras")
