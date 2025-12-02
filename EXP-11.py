import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# ===========================
# 1. DATASET LOADING
# ===========================
# Directory structure:
# archive (11)/
#     img_dir/      → original RGB images
#     ann_dir/      → corresponding mask/annotation images
DATASET_DIR = r"C:\DataSets\archive (11)"
IMG_DIR = os.path.join(DATASET_DIR, "img_dir")
MASK_DIR = os.path.join(DATASET_DIR, "ann_dir")

img_size = (128, 128)    # you can change to 256x256 or as per dataset

# Load training data
train_images = []
train_masks = []
train_img_dir = os.path.join(IMG_DIR, "train")
train_mask_dir = os.path.join(MASK_DIR, "train")

print("Loading training images...")
for filename in os.listdir(train_img_dir):
    if not filename.lower().endswith(".png"):
        continue

    img_path = os.path.join(train_img_dir, filename)
    mask_path = os.path.join(train_mask_dir, filename)

    if not os.path.exists(mask_path):
        continue

    img = load_img(img_path, target_size=img_size)
    img = img_to_array(img) / 255.0
    mask = load_img(mask_path, target_size=img_size, color_mode="grayscale")
    mask = img_to_array(mask) / 255.0
    mask = (mask > 0.5).astype(np.uint8)  # binarize mask: 0 or 1

    train_images.append(img)
    train_masks.append(mask)

# Load validation data
val_images = []
val_masks = []
val_img_dir = os.path.join(IMG_DIR, "val")
val_mask_dir = os.path.join(MASK_DIR, "val")

print("Loading validation images...")
for filename in os.listdir(val_img_dir):
    if not filename.lower().endswith(".png"):
        continue

    img_path = os.path.join(val_img_dir, filename)
    mask_path = os.path.join(val_mask_dir, filename)

    if not os.path.exists(mask_path):
        continue

    img = load_img(img_path, target_size=img_size)
    img = img_to_array(img) / 255.0
    mask = load_img(mask_path, target_size=img_size, color_mode="grayscale")
    mask = img_to_array(mask) / 255.0
    mask = (mask > 0.5).astype(np.uint8)

    val_images.append(img)
    val_masks.append(mask)

X_train = np.array(train_images)
y_train = np.array(train_masks)
X_test = np.array(val_images)
y_test = np.array(val_masks)

# ===========================
# 2. DATA PREPROCESSING & EDA
# ===========================
print("Train:", X_train.shape, "Test:", X_test.shape)

# show sample
plt.figure(figsize=(8,4))
plt.subplot(1,2,1)
plt.imshow(X_train[0])
plt.title("Image")
plt.axis("off")
plt.subplot(1,2,2)
plt.imshow(y_train[0].squeeze(), cmap="gray")
plt.title("Mask")
plt.axis("off")
plt.savefig("sample_image_mask.png")
print("Sample saved as sample_image_mask.png")
plt.close()

# ===========================
# 3. U-Net Model Definition
# ===========================
def build_unet(input_shape):

    inputs = layers.Input(shape=input_shape)

    # Encoder
    c1 = layers.Conv2D(64, 3, activation='relu', padding='same')(inputs)
    c1 = layers.Conv2D(64, 3, activation='relu', padding='same')(c1)
    p1 = layers.MaxPooling2D((2,2))(c1)

    c2 = layers.Conv2D(128, 3, activation='relu', padding='same')(p1)
    c2 = layers.Conv2D(128, 3, activation='relu', padding='same')(c2)
    p2 = layers.MaxPooling2D((2,2))(c2)

    c3 = layers.Conv2D(256, 3, activation='relu', padding='same')(p2)
    c3 = layers.Conv2D(256, 3, activation='relu', padding='same')(c3)
    p3 = layers.MaxPooling2D((2,2))(c3)

    c4 = layers.Conv2D(512, 3, activation='relu', padding='same')(p3)
    c4 = layers.Conv2D(512, 3, activation='relu', padding='same')(c4)
    p4 = layers.MaxPooling2D((2,2))(c4)

    # Bridge
    c5 = layers.Conv2D(1024, 3, activation='relu', padding='same')(p4)
    c5 = layers.Conv2D(1024, 3, activation='relu', padding='same')(c5)

    # Decoder
    u6 = layers.Conv2DTranspose(512, (2,2), strides=(2,2), padding='same')(c5)
    u6 = layers.concatenate([u6, c4])
    c6 = layers.Conv2D(512, 3, activation='relu', padding='same')(u6)
    c6 = layers.Conv2D(512, 3, activation='relu', padding='same')(c6)

    u7 = layers.Conv2DTranspose(256, (2,2), strides=(2,2), padding='same')(c6)
    u7 = layers.concatenate([u7, c3])
    c7 = layers.Conv2D(256, 3, activation='relu', padding='same')(u7)
    c7 = layers.Conv2D(256, 3, activation='relu', padding='same')(c7)

    u8 = layers.Conv2DTranspose(128, (2,2), strides=(2,2), padding='same')(c7)
    u8 = layers.concatenate([u8, c2])
    c8 = layers.Conv2D(128, 3, activation='relu', padding='same')(u8)
    c8 = layers.Conv2D(128, 3, activation='relu', padding='same')(c8)

    u9 = layers.Conv2DTranspose(64, (2,2), strides=(2,2), padding='same')(c8)
    u9 = layers.concatenate([u9, c1])
    c9 = layers.Conv2D(64, 3, activation='relu', padding='same')(u9)
    c9 = layers.Conv2D(64, 3, activation='relu', padding='same')(c9)

    outputs = layers.Conv2D(1, 1, activation='sigmoid')(c9)

    model = Model(inputs=[inputs], outputs=[outputs])
    return model

model = build_unet(input_shape=(img_size[0], img_size[1], 3))
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

# ===========================
# 4. TRAINING & TESTING
# ===========================
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=5,
    batch_size=8
)

# ===========================
# 5. VISUALIZING MODEL ARCHITECTURE
# ===========================
from tensorflow.keras.utils import plot_model
plot_model(model, show_shapes=True, to_file="unet_architecture.png")

# ===========================
# 6. LOSS & ACCURACY CURVES
# ===========================
plt.figure()
plt.plot(history.history['loss'], label='train_loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.title("Loss over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.savefig("loss_curve.png")
print("Loss curve saved as loss_curve.png")
plt.close()

plt.figure()
plt.plot(history.history['accuracy'], label='train_acc')
plt.plot(history.history['val_accuracy'], label='val_acc')
plt.title("Accuracy over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.savefig("accuracy_curve.png")
print("Accuracy curve saved as accuracy_curve.png")
plt.close()

# ===========================
# 7. PREDICTION & MASK VISUALIZATION
# ===========================
preds = model.predict(X_test)

# display a few results
for i in range(3):
    plt.figure(figsize=(12,4))
    plt.subplot(1,3,1)
    plt.imshow(X_test[i])
    plt.title("Input Image")
    plt.axis("off")
    plt.subplot(1,3,2)
    plt.imshow(y_test[i].squeeze(), cmap='gray')
    plt.title("True Mask")
    plt.axis("off")
    plt.subplot(1,3,3)
    plt.imshow((preds[i].squeeze() > 0.5).astype(np.uint8), cmap='gray')
    plt.title("Predicted Mask")
    plt.axis("off")
    plt.savefig(f"prediction_{i}.png")
    plt.close()
print("Predictions saved as prediction_0.png, prediction_1.png, prediction_2.png")

# ===========================
# 8. (Optional) Compute IoU or Dice Score for evaluation
# ===========================
def iou_coef(y_true, y_pred):
    y_true_f = y_true.flatten()
    y_pred_f = y_pred.flatten()
    intersection = np.sum(y_true_f * y_pred_f)
    union = np.sum(y_true_f) + np.sum(y_pred_f) - intersection
    return intersection / (union + 1e-7)

ious = []
for i in range(len(X_test)):
    iou = iou_coef(y_test[i].squeeze(), (preds[i].squeeze() > 0.5).astype(np.uint8))
    ious.append(iou)
print("Mean IoU on test set:", np.mean(ious))
