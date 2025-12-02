import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.datasets import mnist
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay, 
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_curve, auc
)

# ============================================================
# 1. DATASET LOADING
# ============================================================
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

dataset_dir = r"C:\DataSets\archive (12-4)\flowers"
img_size = (64, 64)

datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_gen = datagen.flow_from_directory(
    dataset_dir,
    target_size=img_size,
    batch_size=32,
    class_mode=None,
    subset='training',
    shuffle=True
)

test_gen = datagen.flow_from_directory(
    dataset_dir,
    target_size=img_size,
    batch_size=32,
    class_mode=None,
    subset='validation',
    shuffle=False
)

# Load limited data (500 train, 100 test)
print("Loading training images...")
x_train = []
for i, batch in enumerate(train_gen):
    x_train.append(batch)
    if len(x_train) * 32 >= 500:
        break
x_train = np.concatenate(x_train, axis=0)[:500]

print("Loading test images...")
x_test = []
for i, batch in enumerate(test_gen):
    x_test.append(batch)
    if len(x_test) * 32 >= 100:
        break
x_test = np.concatenate(x_test, axis=0)[:100]

latent_dim = 128

# ============================================================
# 2. EDA + PREPROCESSING
# ============================================================
print("Train Shape:", x_train.shape)
print("Test Shape :", x_test.shape)

fig, ax = plt.subplots(1, 5, figsize=(10, 3))
for i in range(5):
    ax[i].imshow(x_train[i])
    ax[i].set_title(f"Sample {i+1}")
    ax[i].axis("off")
plt.savefig("sample_images.png")
print("Sample images saved as sample_images.png")
plt.close()

# ============================================================
# 3. BUILDING SEQUENTIAL VAE MODEL
# ============================================================

# Encoder
inputs = layers.Input(shape=(64, 64, 3))
x = layers.Conv2D(32, 3, activation="relu", padding="same", strides=2)(inputs)
x = layers.Conv2D(64, 3, activation="relu", padding="same", strides=2)(x)
x = layers.Conv2D(128, 3, activation="relu", padding="same", strides=2)(x)
x = layers.Flatten()(x)

z_mean = layers.Dense(latent_dim)(x)
z_log_var = layers.Dense(latent_dim)(x)

def sampling(args):
    mean, log_var = args
    eps = tf.random.normal(shape=(tf.shape(mean)[0], latent_dim))
    return mean + tf.exp(0.5 * log_var) * eps

z = layers.Lambda(sampling)([z_mean, z_log_var])
encoder = Model(inputs, [z_mean, z_log_var, z], name="Encoder")

# Decoder
latent_inputs = layers.Input(shape=(latent_dim,))
x = layers.Dense(8*8*128, activation="relu")(latent_inputs)
x = layers.Reshape((8,8,128))(x)
x = layers.Conv2DTranspose(128, 3, strides=2, padding="same", activation="relu")(x)
x = layers.Conv2DTranspose(64, 3, strides=2, padding="same", activation="relu")(x)
x = layers.Conv2DTranspose(32, 3, strides=2, padding="same", activation="relu")(x)
outputs = layers.Conv2D(3, 3, padding="same", activation="sigmoid")(x)
decoder = Model(latent_inputs, outputs, name="Decoder")

# VAE model
class VAE(Model):
    def __init__(self, encoder, decoder):
        super(VAE, self).__init__()
        self.encoder = encoder
        self.decoder = decoder

    def train_step(self, data):
        x = data
        with tf.GradientTape() as tape:
            z_mean, z_log_var, z = self.encoder(x)
            reconstructed = self.decoder(z)

            # reconstruction loss
            recon_loss = tf.reduce_mean(
                tf.reduce_sum(tf.keras.losses.binary_crossentropy(x, reconstructed),
                              axis=(1,2))
            )
            # KL divergence
            kl_loss = -0.5 * tf.reduce_mean(
                tf.reduce_sum(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var),
                              axis=1)
            )
            total_loss = recon_loss + kl_loss

        grads = tape.gradient(total_loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))

        return {"loss": total_loss, "recon_loss": recon_loss, "kl_loss": kl_loss}

vae = VAE(encoder, decoder)
vae.compile(optimizer="adam")

# ============================================================
# 4. TRAINING + TESTING MODEL
# ============================================================
print("Training VAE...")
history = vae.fit(x_train, epochs=5, batch_size=32)

# ============================================================
# 5. VISUALIZING MODEL ARCHITECTURE
# ============================================================
tf.keras.utils.plot_model(encoder, to_file="encoder.png", show_shapes=True)
tf.keras.utils.plot_model(decoder, to_file="decoder.png", show_shapes=True)

# ============================================================
# 6. ACCURACY & LOSS CURVES
# ============================================================
plt.plot(history.history["loss"])
plt.title("VAE Training Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.savefig("loss_curve.png")
print("Loss curve saved as loss_curve.png")
plt.close()

# ============================================================
# 7. IMAGE RECONSTRUCTION VISUALIZATION
# ============================================================
print("Generating reconstructions...")
z_mean, z_log_var, z = encoder.predict(x_test[:10])
x_recon = decoder.predict(z)

fig, axes = plt.subplots(2, 10, figsize=(20, 4))
for i in range(10):
    axes[0, i].imshow(x_test[i])
    axes[0, i].set_title("Original")
    axes[0, i].axis("off")
    axes[1, i].imshow(x_recon[i])
    axes[1, i].set_title("Reconstructed")
    axes[1, i].axis("off")
plt.savefig("reconstructions.png")
print("Reconstructions saved as reconstructions.png")
plt.close()

# ============================================================
# 8. NOVEL IMAGE GENERATION
# ============================================================
print("Generating novel images...")
z_samples = np.random.normal(0, 1, size=(10, latent_dim))
generated = decoder.predict(z_samples)

fig, axes = plt.subplots(1, 10, figsize=(20, 2))
for i in range(10):
    axes[i].imshow(generated[i])
    axes[i].set_title(f"Gen {i+1}")
    axes[i].axis("off")
plt.savefig("generated_images.png")
print("Generated images saved as generated_images.png")
plt.close()

print("\nVAE training complete!")
