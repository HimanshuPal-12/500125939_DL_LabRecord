import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
import matplotlib.pyplot as plt
import numpy as np
import os

# ---------------------------------------------------------
# Dataset Directory (update as needed)
# ---------------------------------------------------------
dataset_dir = r"C:\Users\aksha\Downloads\archive\Corn_3_Classes_Image_Dataset"

# ---------------------------------------------------------
# Image Preprocessing + Augmentation
# ---------------------------------------------------------
img_size = (224, 224)

datagen_train = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.3  # 70% train, 30% validation+test
)

datagen_test = ImageDataGenerator(rescale=1./255, validation_split=0.3)

train_gen = datagen_train.flow_from_directory(
    dataset_dir,
    target_size=img_size,
    batch_size=32,
    class_mode="categorical",
    subset="training"
)

val_gen = datagen_test.flow_from_directory(
    dataset_dir,
    target_size=img_size,
    batch_size=32,
    class_mode="categorical",
    subset="validation"
)

# Use validation set as test set for evaluation
test_gen = datagen_test.flow_from_directory(
    dataset_dir,
    target_size=img_size,
    batch_size=32,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

num_classes = train_gen.num_classes

# ---------------------------------------------------------
# Pretrained Base Model (MobileNetV2)
# ---------------------------------------------------------
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False  # Freeze pretrained layers

# ---------------------------------------------------------
# Custom Classification Head
# ---------------------------------------------------------
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation="relu")(x)
output_layer = Dense(num_classes, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=output_layer)

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# ---------------------------------------------------------
# Training
# ---------------------------------------------------------
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=10
)

# ---------------------------------------------------------
# Evaluate on Test Set
# ---------------------------------------------------------
test_loss, test_acc = model.evaluate(test_gen)
print("Test Accuracy:", test_acc)

# ---------------------------------------------------------
# Accuracy & Loss Curves
# ---------------------------------------------------------
plt.figure()
plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])
plt.title("Accuracy Curve")
plt.xlabel("Epoch")
plt.legend(["Train", "Validation"])
plt.show()

plt.figure()
plt.plot(history.history["loss"])
plt.plot(history.history["val_loss"])
plt.title("Loss Curve")
plt.xlabel("Epoch")
plt.legend(["Train", "Validation"])
plt.show()

# ---------------------------------------------------------
# Predictions
# ---------------------------------------------------------
pred_prob = model.predict(test_gen)
pred_classes = np.argmax(pred_prob, axis=1)
true_classes = test_gen.classes

# ---------------------------------------------------------
# Confusion Matrix
# ---------------------------------------------------------
cm = confusion_matrix(true_classes, pred_classes)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=test_gen.class_indices.keys())
disp.plot(cmap="Blues")
plt.show()

print("\nClassification Report:\n")
print(classification_report(true_classes, pred_classes, target_names=test_gen.class_indices.keys()))

# ---------------------------------------------------------
# Show Predictions on Sample Images
# ---------------------------------------------------------
sample_images, sample_labels = next(test_gen)
pred_sample = model.predict(sample_images)
pred_idx = np.argmax(pred_sample, axis=1)
label_map = {v: k for k, v in test_gen.class_indices.items()}

plt.figure(figsize=(12, 12))
for i in range(9):
    plt.subplot(3, 3, i+1)
    plt.imshow(sample_images[i])
    plt.title(f"Pred: {label_map[pred_idx[i]]}")
    plt.axis("off")
plt.show()
