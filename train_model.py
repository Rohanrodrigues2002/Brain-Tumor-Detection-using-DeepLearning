from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

# -----------------------------
# CONFIGURATION
# -----------------------------
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS_STAGE1 = 4   # CPU-friendly
EPOCHS_STAGE2 = 2   # Light fine-tuning

# -----------------------------
# DATA GENERATORS
# -----------------------------
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=10,
    zoom_range=0.1,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

train_data = train_datagen.flow_from_directory(
    "Dataset/Training",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=True
)

test_data = test_datagen.flow_from_directory(
    "Dataset/Testing",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

print("Class indices:", train_data.class_indices)
# Expected: {'no_tumor': 0, 'tumor': 1}

# -----------------------------
# VGG16 BASE MODEL
# -----------------------------
base_model = VGG16(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False  # Stage 1

# -----------------------------
# MODEL
# -----------------------------
model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(256, activation="relu"),
    Dropout(0.5),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# -----------------------------
# STAGE 1 TRAINING
# -----------------------------
history1 = model.fit(
    train_data,
    epochs=EPOCHS_STAGE1,
    validation_data=test_data
)

# -----------------------------
# STAGE 2: LIGHT FINE-TUNING
# -----------------------------
base_model.trainable = True
for layer in base_model.layers[:-3]:
    layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

history2 = model.fit(
    train_data,
    epochs=EPOCHS_STAGE2,
    validation_data=test_data
)

# -----------------------------
# PLOTS
# -----------------------------
plt.figure()
plt.plot(history1.history['accuracy'] + history2.history['accuracy'], label="Train Accuracy")
plt.plot(history1.history['val_accuracy'] + history2.history['val_accuracy'], label="Val Accuracy")
plt.legend()
plt.title("Accuracy")
plt.show()

plt.figure()
plt.plot(history1.history['loss'] + history2.history['loss'], label="Train Loss")
plt.plot(history1.history['val_loss'] + history2.history['val_loss'], label="Val Loss")
plt.legend()
plt.title("Loss")
plt.show()

# -----------------------------
# SAVE MODEL
# -----------------------------
model.save("VGG16_BrainTumor_Final_CPU.h5")
print("✅ Model saved successfully")
