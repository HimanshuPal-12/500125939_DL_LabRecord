import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.utils import plot_model, img_to_array
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# ============================================================
# 1. Dataset Loading
# ============================================================
import zipfile

csv_path = r"C:\DataSets\archive (9)\df.csv"
images_dir = r"C:\DataSets\archive (9)\images\images"

# Read the CSV file directly
df = pd.read_csv(csv_path)

print(df.head())

# ============================================================
# 2. EDA + Preprocessing
# ============================================================
print(df['LabelName'].value_counts())

# Limit dataset size for faster training (use first 2000 samples)
df = df.head(2000)
print(f"\nUsing {len(df)} samples for training")

# encode classes
le = LabelEncoder()
df['label_enc'] = le.fit_transform(df['LabelName'])

# collect training data from bounding boxes
X = []
y = []

print("Loading images...")
for i in range(len(df)):
    row = df.iloc[i]
    img_path = os.path.join(images_dir, row['ImageID'] + '.jpg')
    
    try:
        # Read image
        img = cv2.imread(img_path)
        
        # Convert normalized coordinates to pixel coordinates
        h_img, w_img = img.shape[:2]
        x1 = int(row['XMin'] * w_img)
        x2 = int(row['XMax'] * w_img)
        y1 = int(row['YMin'] * h_img)
        y2 = int(row['YMax'] * h_img)
        
        crop = img[y1:y2, x1:x2]
        
        crop = cv2.resize(crop, (224, 224))
        crop = img_to_array(crop) / 255.0
        X.append(crop)
        y.append(row['label_enc'])
    except Exception as e:
        continue
    
    # Progress indicator
    if (i + 1) % 200 == 0:
        print(f"Processed {i + 1}/{len(df)} images")

X = np.array(X)
y = np.array(y)
print(f"Loaded {len(X)} images successfully")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ============================================================
# 3. Building the R-CNN Classifier (Sequential CNN Head)
# ============================================================
base_model = MobileNetV2(include_top=False, weights='imagenet', input_shape=(224,224,3))
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
output = Dense(len(le.classes_), activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# ============================================================
# 4. Training + Testing
# ============================================================
history = model.fit(
    X_train, y_train,
    batch_size=32,
    epochs=10,
    validation_split=0.2
)

loss, acc = model.evaluate(X_test, y_test)
print("Test Accuracy:", acc)

# ============================================================
# 5. Visualizing Model Architecture
# ============================================================
plot_model(model, to_file="rcnn_model.png", show_shapes=True)

# ============================================================
# 6. Accuracy & Loss Curves
# ============================================================
plt.figure()
plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])
plt.title("Training vs Validation Accuracy")
plt.legend(["Train", "Validation"])
plt.savefig("accuracy_curve.png")
print("Accuracy curve saved as accuracy_curve.png")
plt.close()

plt.figure()
plt.plot(history.history["loss"])
plt.plot(history.history["val_loss"])
plt.title("Training vs Validation Loss")
plt.legend(["Train", "Validation"])
plt.savefig("loss_curve.png")
print("Loss curve saved as loss_curve.png")
plt.close()

# ============================================================
# 7. Confusion Matrix
# ============================================================
y_pred = np.argmax(model.predict(X_test), axis=1)

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=le.classes_)
disp.plot(cmap='Blues')
plt.savefig("confusion_matrix.png")
print("Confusion matrix saved as confusion_matrix.png")
plt.close()

# ============================================================
# 8. Key Performance Metrics
# ============================================================
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))
