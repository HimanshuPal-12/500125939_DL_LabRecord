import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    accuracy_score, precision_score, recall_score, f1_score
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.losses import MeanSquaredError, BinaryCrossentropy

# ======================================================
# Dataset Loading & Preprocessing
# ======================================================
data = pd.read_csv(r"C:\DataSets\train.csv.zip")

# Separate features and target
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# Encode categorical features
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
for col in X.select_dtypes(include=['object']).columns:
    X[col] = le.fit_transform(X[col])

# Encode target variable
y = le.fit_transform(y)

# Convert to numpy arrays
X = X.values

# Feature scaling
sc = StandardScaler()
X = sc.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ======================================================
# Activation Function Visualization
# ======================================================
x = np.linspace(-10, 10, 300)

sigmoid = 1 / (1 + np.exp(-x))
relu = np.maximum(0, x)
tanh = np.tanh(x)

plt.figure()
plt.plot(x, sigmoid, label="Sigmoid")
plt.plot(x, relu, label="ReLU")
plt.plot(x, tanh, label="Tanh")
plt.title("Activation Function Visualization")
plt.xlabel("Input")
plt.ylabel("Output")
plt.legend()
plt.show()

# ======================================================
# Loss Function Visualization (MSE & Binary CE)
# ======================================================
y_true = np.array([0, 1])
y_pred_vals = np.linspace(0.001, 0.999, 100)

mse = [(yt - yp)**2 for yp in y_pred_vals for yt in y_true]
ce = [-(yt * np.log(yp) + (1 - yt) * np.log(1 - yp)) for yp in y_pred_vals for yt in y_true]

plt.figure()
plt.plot(y_pred_vals, mse[0::2], label="MSE (y=0)")
plt.plot(y_pred_vals, mse[1::2], label="MSE (y=1)")
plt.title("Mean Squared Error (MSE)")
plt.xlabel("Predicted Value")
plt.ylabel("Loss")
plt.legend()
plt.show()

plt.figure()
plt.plot(y_pred_vals, ce[0::2], label="Cross Entropy (y=0)")
plt.plot(y_pred_vals, ce[1::2], label="Cross Entropy (y=1)")
plt.title("Binary Cross Entropy (CE)")
plt.xlabel("Predicted Value")
plt.ylabel("Loss")
plt.legend()
plt.show()

# ======================================================
# Multi-Layer Perceptron (MLP) Model
# ======================================================
model = Sequential()
model.add(Dense(32, activation="relu", input_shape=(X_train.shape[1],)))
model.add(Dense(16, activation="relu"))
model.add(Dense(1, activation="sigmoid"))

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# ======================================================
# Training
# ======================================================
history = model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

# ======================================================
# Accuracy & Loss Curves
# ======================================================
plt.figure()
plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])
plt.title("Accuracy Curve")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(["Train", "Validation"])
plt.show()

plt.figure()
plt.plot(history.history["loss"])
plt.plot(history.history["val_loss"])
plt.title("Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend(["Train", "Validation"])
plt.show()

# ======================================================
# Evaluation
# ======================================================
y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int)

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.show()

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
