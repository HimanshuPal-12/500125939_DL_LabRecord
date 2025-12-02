import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.optimizers import SGD, Adam
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.losses import MeanSquaredError, BinaryCrossentropy

# ============================================================
# (a) Activation Functions & Visualization
# ============================================================
x = np.linspace(-10, 10, 500)

sigmoid = 1 / (1 + np.exp(-x))
relu = np.maximum(0, x)
tanh = np.tanh(x)
softmax = np.exp(x) / np.sum(np.exp(x))

plt.figure()
plt.plot(x, sigmoid, label="Sigmoid")
plt.plot(x, relu, label="ReLU")
plt.plot(x, tanh, label="Tanh")
plt.title("Activation Functions")
plt.legend()
plt.show()

plt.figure()
plt.plot(x, softmax, label="Softmax Distribution")
plt.title("Softmax Function")
plt.legend()
plt.show()

# ============================================================
# (b) Loss Functions Visualization (MSE & Cross-Entropy)
# ============================================================
y_true = np.array([0, 1])
y_pred_vals = np.linspace(0.001, 0.999, 100)

mse_vals = [(yt - yp) ** 2 for yp in y_pred_vals for yt in y_true]
ce_vals = [
    -(yt * np.log(yp) + (1 - yt) * np.log(1 - yp))
    for yp in y_pred_vals for yt in y_true
]

plt.figure()
plt.plot(y_pred_vals, [mse_vals[i] for i in range(0, 200, 2)], label="MSE (y=0)")
plt.plot(y_pred_vals, [mse_vals[i] for i in range(1, 200, 2)], label="MSE (y=1)")
plt.title("MSE Loss Behavior")
plt.legend()
plt.show()

plt.figure()
plt.plot(y_pred_vals, [ce_vals[i] for i in range(0, 200, 2)], label="CE (y=0)")
plt.plot(y_pred_vals, [ce_vals[i] for i in range(1, 200, 2)], label="CE (y=1)")
plt.title("Cross-Entropy Loss Behavior")
plt.legend()
plt.show()

# ============================================================
# (c) Manual Backpropagation Implementation
# ============================================================
def sigmoid_func(z):
    return 1 / (1 + np.exp(-z))

def sigmoid_derivative(z):
    s = sigmoid_func(z)
    return s * (1 - s)

# Simple NN: 2 inputs → 2 hidden → 1 output
X = np.array([[0, 1]])
y = np.array([[1]])

w1 = np.random.rand(2, 2)
b1 = np.random.rand(1, 2)
w2 = np.random.rand(2, 1)
b2 = np.random.rand(1, 1)

lr = 0.1

for i in range(200):
    z1 = np.dot(X, w1) + b1
    a1 = sigmoid_func(z1)

    z2 = np.dot(a1, w2) + b2
    a2 = sigmoid_func(z2)

    loss = (y - a2) ** 2

    dloss_da2 = -2 * (y - a2)
    da2_dz2 = sigmoid_derivative(z2)
    dz2_dw2 = a1

    grad_w2 = np.dot(a1.T, dloss_da2 * da2_dz2)
    grad_b2 = dloss_da2 * da2_dz2

    dloss_da1 = np.dot(dloss_da2 * da2_dz2, w2.T)
    da1_dz1 = sigmoid_derivative(z1)
    dz1_dw1 = X

    grad_w1 = np.dot(X.T, dloss_da1 * da1_dz1)
    grad_b1 = dloss_da1 * da1_dz1

    w2 -= lr * grad_w2
    b2 -= lr * grad_b2
    w1 -= lr * grad_w1
    b1 -= lr * grad_b1

print("Final Output after Backprop:", a2)

# ============================================================
# (d) Optimizer Comparison (SGD, Momentum, Adam)
# ============================================================
X_train = np.random.rand(500, 2)
y_train = np.where(np.sum(X_train, axis=1) > 1, 1, 0)

optimizers = {
    "SGD": SGD(learning_rate=0.1),
    "Momentum": SGD(learning_rate=0.1, momentum=0.9),
    "Adam": Adam(learning_rate=0.1)
}

for name, opt in optimizers.items():
    model = Sequential()
    model.add(Dense(8, activation='relu', input_shape=(2,)))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer=opt, loss='binary_crossentropy', metrics=['accuracy'])

    history = model.fit(X_train, y_train, epochs=20, batch_size=16, verbose=0)

    plt.plot(history.history['loss'], label=f"{name}")

plt.title("Optimizer Loss Comparison")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()
