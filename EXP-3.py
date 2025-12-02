import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, confusion_matrix, ConfusionMatrixDisplay,
    precision_score, recall_score, f1_score, roc_curve, auc
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# -------------------------------
# Dataset Loading
# -------------------------------
data = pd.read_csv(r"C:\DataSets\BMW_Car_Sales_Classification.csv")

# -------------------------------
# Preprocessing
# -------------------------------
# Separate features and target
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# Encode categorical features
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

# -------------------------------
# Basic Neural Network Model
# -------------------------------
model = Sequential()
model.add(Dense(16, activation='relu', input_shape=(X_train.shape[1],)))
model.add(Dense(8, activation='relu'))
model.add(Dense(1, activation='sigmoid'))  # For binary classification

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# -------------------------------
# Training
# -------------------------------
history = model.fit(X_train, y_train, epochs=25, batch_size=32, validation_split=0.2, verbose=1)

# -------------------------------
# Evaluation
# -------------------------------
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print("Test Accuracy:", acc)

# -------------------------------
# Plot Accuracy & Loss
# -------------------------------
plt.figure()
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title("Accuracy Curve")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(["Train", "Validation"])
plt.show()

plt.figure()
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title("Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend(["Train", "Validation"])
plt.show()

# -------------------------------
# Predictions
# -------------------------------
y_pred = model.predict(X_test)
y_pred_class = (y_pred > 0.5).astype(int)

# -------------------------------
# Confusion Matrix
# -------------------------------
cm = confusion_matrix(y_test, y_pred_class)
print("Confusion Matrix:\n", cm)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.show()

# -------------------------------
# Performance Metrics
# -------------------------------
accuracy = accuracy_score(y_test, y_pred_class)
print("Accuracy:", accuracy)

# Check if we have a proper binary classification confusion matrix
if cm.size == 4:
    TN, FP, FN, TP = cm.ravel()
    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0
    precision = precision_score(y_test, y_pred_class, zero_division=0)
    recall_sensitivity = recall_score(y_test, y_pred_class, zero_division=0)
    f1 = f1_score(y_test, y_pred_class, zero_division=0)
    
    print("Precision:", precision)
    print("Sensitivity (Recall):", recall_sensitivity)
    print("Specificity:", specificity)
    print("F1 Score:", f1)
    
    # ROC curve only for binary classification with both classes present
    if len(np.unique(y_test)) == 2:
        fpr, tpr, thresholds = roc_curve(y_test, y_pred)
        roc_auc = auc(fpr, tpr)
        print("AUC:", roc_auc)
        
        # -------------------------------
        # ROC Curve
        # -------------------------------
        plt.figure()
        plt.plot(fpr, tpr)
        plt.plot([0, 1], [0, 1], linestyle='--')
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.show()
    else:
        print("ROC curve skipped: only one class present in test set")
else:
    print("Warning: Confusion matrix doesn't have 4 elements.")
