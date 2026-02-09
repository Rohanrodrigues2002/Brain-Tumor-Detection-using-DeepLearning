import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

model = load_model("model/VGG16_BrainTumor_Final_CPU.h5")

test_datagen = ImageDataGenerator(rescale=1./255)

test_data = test_datagen.flow_from_directory(
    "Dataset/Testing",
    target_size=(224, 224),
    batch_size=16,
    class_mode="binary",
    shuffle=False
)

# Predictions
predictions = model.predict(test_data)
y_pred = (predictions > 0.5).astype(int).reshape(-1)
y_true = test_data.classes

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Tumor", "Tumor"],
            yticklabels=["No Tumor", "Tumor"])

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# Classification Report
print(classification_report(y_true, y_pred, target_names=["No Tumor", "Tumor"]))
