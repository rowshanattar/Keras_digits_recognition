
'''
This is a simple Keras demo that creates a feedforward neural network model using the Sequential API. The model consists of an input layer, two hidden layers with ReLU activation, and an output layer with softmax activation for multi-class classification. we will use the pyhton datasets of handwritten digits to train and evaluate the model.'''

#import necessary libraries
from keras import layers, models
import keras
import numpy as np
import matplotlib.pyplot as plt
import polar as pl
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_digits

#load the digits dataset and split it into training and testing sets
digits = load_digits()
n_samples = len(digits.images)
data = digits.images.reshape((n_samples, -1))
X_train, X_test, y_train, y_test = train_test_split(data, digits.target, test_size=0.2, random_state=42)

#define the model architecture using the Sequential API
model = models.Sequential(
    [
        layers.Input(shape=(64,)),
        layers.Dense(16, activation='relu'),
        layers.Dense(8, activation='relu'),
        layers.Dense(10, activation='softmax')
    ]
)
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

#train the model using the training data
history = model.fit(
    X_train, y_train,
    epochs=30,
    batch_size=32,
)

#evaluate the model using the testing data
model.evaluate(X_test,y_test)
probs = model.predict(X_test)
preds = np.argmax(probs, axis=1)

#plotting the training history
h = history.history
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(h['loss'], label='Training Loss')
axes[0].plot(h['val_loss'], label='Validation Loss')
axes[0].set_title('Loss over epochs')

axes[1].plot(h['accuracy'], label='Training Accuracy')
axes[1].plot(h['val_accuracy'], label='Validation Accuracy')
axes[1].set_title('Accuracy over epochs')

#prevent underfitting/overfitting by adding dropout layers and regularization + callsbacks

callbacks = [
    keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    keras.callbacks.ModelCheckpoint('best_model.h5', save_best_only=True, monitor='val_loss')
]
model.fit(
    X_train, y_train,
    epochs=200,
    batch_size=32,
    validation_split=0.2,
    callbacks=callbacks
)

#save the model
model.save('final_model.h5')
#loading
#model = keras.models.load_model('final_model.h5')