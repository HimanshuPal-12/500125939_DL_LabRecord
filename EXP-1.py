# ============================================
# 1. Installing Frameworks (run these in terminal)
# ============================================
# pip install tensorflow
# pip install keras
# pip install torch torchvision torchaudio

# ============================================
# 2. Importing Frameworks
# ============================================
import tensorflow as tf
import keras
import torch

# ============================================
# 3. Checking Versions
# ============================================
print("TensorFlow Version:", tf.__version__)
print("Keras Version:", keras.__version__)
print("PyTorch Version:", torch.__version__)

# ============================================
# 4. Verifying GPU Availability
# ============================================
print("\nTensorFlow GPU:", tf.config.list_physical_devices('GPU'))
print("PyTorch CUDA Available:", torch.cuda.is_available())

# ============================================
# 5. Creating Simple Tensors
# ============================================
print("\n--- Tensor Creation ---")

# TensorFlow
a = tf.constant([1, 2, 3])
print("TensorFlow Tensor:", a)

# Keras (same as TF, since modern Keras = tf.keras)
from tensorflow import keras as tf_keras

# PyTorch
b = torch.tensor([1, 2, 3])
print("PyTorch Tensor:", b)

# ============================================
# 6. Creating Simple Models
# ============================================
print("\n--- TensorFlow/Keras Simple Model ---")

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

model_tf = Sequential([
    Dense(8, activation='relu', input_shape=(4,)),
    Dense(1)
])
model_tf.summary()

print("\n--- PyTorch Simple Model ---")

import torch.nn as nn

class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.fc = nn.Linear(4, 1)

    def forward(self, x):
        return self.fc(x)

model_torch = SimpleModel()
print(model_torch)
