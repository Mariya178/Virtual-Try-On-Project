import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.regularizers import l2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import confusion_matrix, classification_report

# Set dataset paths
DATASET_PATH = r"C:\Users\ABC\Desktop\VirtualTryOn\Virtual Trial Room for Online Shopping\Virtual Trial Room for Online Shopping\CODE\Virtual Trail Room\data\viton_resize\train"  # Change this to your dataset path
CLOTH_DIR = os.path.join(DATASET_PATH, "C:\Users\ABC\Desktop\VirtualTryOn\Virtual Trial Room for Online Shopping\Virtual Trial Room for Online Shopping\CODE\Virtual Trail Room\data\viton_resize\train\cloth")
HUMAN_DIR = os.path.join(DATASET_PATH, "C:\Users\ABC\Desktop\VirtualTryOn\Virtual Trial Room for Online Shopping\Virtual Trial Room for Online Shopping\CODE\Virtual Trail Room\data\viton_resize\train\image")

# Image dimensions
IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 20
LR = 0.0001  # Reduced learning rate

# Function to load and preprocess images
def load_images(image_dir, label):
    images, labels = [], []
    file_list = os.listdir(image_dir)
    for file in file_list:
        img_path = os.path.join(image_dir, file)
        img = cv2.imread(img_path)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0  # Normalize
        images.append(img)
        labels.append(label)
    return np.array(images), np.array(labels)

# Load data
print("Loading dataset...")
cloth_images, cloth_labels = load_images(CLOTH_DIR, label=0)  # 0 = Cloth
human_images, human_labels = load_images(HUMAN_DIR, label=1)  # 1 = Human

# Combine both datasets
X = np.concatenate((cloth_images, human_images), axis=0)
y = np.concatenate((cloth_labels, human_labels), axis=0)

# Shuffle dataset
shuffle_idx = np.random.permutation(len(X))
X, y = X[shuffle_idx], y[shuffle_idx]

# Split into training and validation
split = int(0.8 * len(X))
X_train, X_val = X[:split], X[split:]
y_train, y_val = y[:split], y[split:]

# Data Augmentation
train_datagen = ImageDataGenerator(
    rotation_range=20, width_shift_range=0.2, height_shift_range=0.2,
    horizontal_flip=True, zoom_range=0.3, shear_range=0.2
)
val_datagen = ImageDataGenerator()

# Define CNN model with L2 regularization and dropout
def build_model():
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', kernel_regularizer=l2(0.001), input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        BatchNormalization(),
        MaxPooling2D(2,2),

        Conv2D(64, (3,3), activation='relu', kernel_regularizer=l2(0.001)),
        BatchNormalization(),
        MaxPooling2D(2,2),

        Conv2D(128, (3,3), activation='relu', kernel_regularizer=l2(0.001)),
        BatchNormalization(),
        MaxPooling2D(2,2),

        Flatten(),
        Dense(256, activation='relu', kernel_regularizer=l2(0.001)),
        Dropout(0.6),  # Increased dropout
        Dense(1, activation='sigmoid')  # Binary classification
    ])
    
    model.compile(optimizer=Adam(learning_rate=LR), loss='binary_crossentropy', metrics=['accuracy'])
    return model

# Build model
model = build_model()
model.summary()

# Implement Early Stopping
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# Train model
history = model.fit(
    train_datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
    validation_data=val_datagen.flow(X_val, y_val, batch_size=BATCH_SIZE),
    epochs=EPOCHS,
    verbose=1,
    callbacks=[early_stopping]
)

# Save model
model.save("viton_cnn_model.keras")  # New format recommended by TensorFlow
print("Model training complete and saved as viton_cnn_model.keras")

# Plot training results
plt.figure(figsize=(12, 5))

# Accuracy plot
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy', color='blue')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', color='orange')
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy")
plt.legend()

# Loss plot
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss', color='blue')
plt.plot(history.history['val_loss'], label='Validation Loss', color='orange')
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()

plt.show()

# Confusion Matrix
y_pred = model.predict(X_val)
y_pred_classes = (y_pred > 0.5).astype("int32")

cm = confusion_matrix(y_val, y_pred_classes)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Cloth', 'Human'], yticklabels=['Cloth', 'Human'])
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.show()

# Print Classification Report
print("Classification Report:\n", classification_report(y_val, y_pred_classes, target_names=['Cloth', 'Human']))
