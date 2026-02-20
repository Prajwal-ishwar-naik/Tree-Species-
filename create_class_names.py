import json
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Path to your dataset
dataset_path = "Tree_Species_Dataset"

# Only need generator to get class indices
train_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_gen = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='training',
    seed=42
)

# Get class names
class_names = list(train_gen.class_indices.keys())

# Save to JSON
with open("class_names.json", "w") as f:
    json.dump(class_names, f)

print("✅ class_names.json created successfully!")