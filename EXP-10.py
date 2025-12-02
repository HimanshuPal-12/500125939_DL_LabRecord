import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
from tensorflow.keras.utils import plot_model
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

# ============================================================
# 1. DATASET LOADING
# ============================================================
dataset_dir = r"C:\DataSets\archive(10)"

img_size = (150, 150)
batch_size = 32

train_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
test_datagen  = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_gen = train_datagen.flow_from_directory(
    dataset_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical",
    subset="training"
)

test_gen = test_datagen.flow_from_directory(
    dataset_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

num_classes = train_gen.num_classes
class_names = list(train_gen.class_indices.keys())

# ============================================================
# 2. EDA – SHOW SAMPLE IMAGES
# ============================================================
sample_imgs, sample_labels = next(train_gen)
plt.figure(figsize=(10, 10))
for i in range(9):
    plt.subplot(3, 3, i+1)
    plt.imshow(sample_imgs[i])
    plt.title(class_names[np.argmax(sample_labels[i])])
    plt.axis("off")
plt.savefig("sample_images.png")
print("Sample images saved as sample_images.png")
plt.close()

# ============================================================
# 3. BUILDING A BASIC CNN MODEL
# ============================================================
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(150,150,3)),
    layers.MaxPooling2D(2,2),
    
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ============================================================
# 4. TRAINING THE MODEL
# ============================================================
history = model.fit(
    train_gen,
    validation_data=test_gen,
    epochs=3
)

# ============================================================
# 5. VISUALIZING MODEL ARCHITECTURE
# ============================================================
plot_model(model, show_layer_names=True, show_shapes=True, to_file="basic_cnn_model.png")

# ============================================================
# 6. PLOTTING ACCURACY & LOSS CURVES
# ============================================================
plt.figure()
plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])
plt.title("Training & Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(["Train", "Validation"])
plt.savefig("accuracy_curve.png")
print("Accuracy curve saved as accuracy_curve.png")
plt.close()

plt.figure()
plt.plot(history.history["loss"])
plt.plot(history.history["val_loss"])
plt.title("Training & Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend(["Train", "Validation"])
plt.savefig("loss_curve.png")
print("Loss curve saved as loss_curve.png")
plt.close()

# ============================================================
# 7. CONFUSION MATRIX
# ============================================================
pred_prob = model.predict(test_gen)
predicted_classes = np.argmax(pred_prob, axis=1)
true_classes = test_gen.classes

cm = confusion_matrix(true_classes, predicted_classes)
disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
disp.plot(cmap="Blues")
plt.savefig("confusion_matrix.png")
print("Confusion matrix saved as confusion_matrix.png")
plt.close()

# ============================================================
# 8. PERFORMANCE METRICS
# ============================================================
print("\nClassification Report:")
print(classification_report(true_classes, predicted_classes, target_names=class_names))
