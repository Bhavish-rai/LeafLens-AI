"""
LeafLens AI - Leaf Validation Model Training Script
Trains a lightweight binary classifier to validate whether an uploaded image
is a valid plant leaf image (healthy or diseased, including hand-held leaves)
or a non-leaf image (person, animal, vehicle, object, landscape, noise, etc.).
"""

import os
import glob
import json
import random
import time
import urllib.request
import io
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
os.environ["KERAS_HOME"] = str(ROOT / ".keras")

import tensorflow as tf

MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data" / "PlantVillage" / "raw" / "color"
OUTPUT_MODEL_PATH = MODELS_DIR / "leaflens_validator.keras"
METRICS_PATH = ROOT / "reports" / "validator_metrics.json"

IMAGE_SIZE = (224, 224)
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


# =========================================================
# 1. CURATED NON-LEAF IMAGE URLS (REPRESENTATIVE TEST & TRAIN)
# =========================================================

NEGATIVE_URLS = {
    "person": [
        "https://images.unsplash.com/photo-1544005313-94ddf0286df2?w=300",
        "https://images.unsplash.com/photo-1507003211169-0a1dd7228f2d?w=300",
        "https://images.unsplash.com/photo-1500648767791-00dcc994a43e?w=300",
        "https://images.unsplash.com/photo-1494790108377-be9c29b29330?w=300",
        "https://images.unsplash.com/photo-1534528741775-53994a69daeb?w=300",
        "https://images.unsplash.com/photo-1522075469751-3a6694fb2f61?w=300",
        "https://images.unsplash.com/photo-1517841905240-472988babdf9?w=300",
        "https://images.unsplash.com/photo-1539571696357-5a69c17a67c6?w=300",
        "https://images.unsplash.com/photo-1519085360753-af0119f7cbe7?w=300",
        "https://images.unsplash.com/photo-1506794778202-cad84cf45f1d?w=300",
        "https://images.unsplash.com/photo-1573496359142-b8d87734a5a2?w=300",
        "https://images.unsplash.com/photo-1560250097-0b93528c311a?w=300",
        "https://images.unsplash.com/photo-1531746020798-e6953c6e8e04?w=300",
        "https://images.unsplash.com/photo-1524504388940-b1c1722653e1?w=300",
        "https://images.unsplash.com/photo-1508214751196-bcfd4ca60f91?w=300",
    ],
    "animal": [
        "https://images.unsplash.com/photo-1543466835-00a7907e9de1?w=300",
        "https://images.unsplash.com/photo-1514888286974-6c03e2ca1dba?w=300",
        "https://images.unsplash.com/photo-1552053831-71594a27632d?w=300",
        "https://images.unsplash.com/photo-1474511320723-9a56873867b5?w=300",
        "https://images.unsplash.com/photo-1444464666168-49d633b86797?w=300",
        "https://images.unsplash.com/photo-1537151608828-ea2b11777ee8?w=300",
        "https://images.unsplash.com/photo-1548767797-d8c844163c4c?w=300",
        "https://images.unsplash.com/photo-1546182990-dffeafbe841d?w=300",
        "https://images.unsplash.com/photo-1561037404-61cd46aa615b?w=300",
        "https://images.unsplash.com/photo-1535268647677-300dbf3d78d1?w=300",
        "https://images.unsplash.com/photo-1574158622682-e40e69881006?w=300",
        "https://images.unsplash.com/photo-1583511655857-d19b40a7a54e?w=300",
        "https://images.unsplash.com/photo-1497752531616-c3afd9760a11?w=300",
        "https://images.unsplash.com/photo-1534188753412-3e26d0d618d6?w=300",
        "https://images.unsplash.com/photo-1517849845537-4d257902454a?w=300",
    ],
    "vehicle": [
        "https://images.unsplash.com/photo-1503376780353-7e6692767b70?w=300",
        "https://images.unsplash.com/photo-1511919884226-fd3cad34687c?w=300",
        "https://images.unsplash.com/photo-1558981403-c5f9899a28bc?w=300",
        "https://images.unsplash.com/photo-1519074069444-1ba4ea16e6f9?w=300",
        "https://images.unsplash.com/photo-1494976388531-d1058494cdd8?w=300",
        "https://images.unsplash.com/photo-1533473359331-0135ef1b58bf?w=300",
        "https://images.unsplash.com/photo-1552519507-da3b142c6e3d?w=300",
        "https://images.unsplash.com/photo-1542282088-72c9c27ed0cd?w=300",
        "https://images.unsplash.com/photo-1502877338535-766e1452684a?w=300",
        "https://images.unsplash.com/photo-1517524008697-84bbe3c3fd98?w=300",
        "https://images.unsplash.com/photo-1492144534655-ae79c964c9d7?w=300",
        "https://images.unsplash.com/photo-1489824904134-891ab64532f1?w=300",
        "https://images.unsplash.com/photo-1508974239320-0a029497e820?w=300",
        "https://images.unsplash.com/photo-1549399542-7e3f8b79c341?w=300",
        "https://images.unsplash.com/photo-1525609004556-c46c7d6cf023?w=300",
    ],
    "object": [
        "https://images.unsplash.com/photo-1517336714731-489689fd1ca8?w=300",
        "https://images.unsplash.com/photo-1514432324607-a09d9b4aefdd?w=300",
        "https://images.unsplash.com/photo-1586023492125-27b2c045efd7?w=300",
        "https://images.unsplash.com/photo-1505740420928-5e560c06d30e?w=300",
        "https://images.unsplash.com/photo-1526170375885-4d8ecf77b99f?w=300",
        "https://images.unsplash.com/photo-1523275335684-37898b6baf30?w=300",
        "https://images.unsplash.com/photo-1546868871-7041f2a55e12?w=300",
        "https://images.unsplash.com/photo-1584917865442-de89df76afd3?w=300",
        "https://images.unsplash.com/photo-1572635196237-14b3f281503f?w=300",
        "https://images.unsplash.com/photo-1544816155-12df9643f363?w=300",
        "https://images.unsplash.com/photo-1509783236416-c9ad59bae472?w=300",
        "https://images.unsplash.com/photo-1583394838336-acd977736f90?w=300",
        "https://images.unsplash.com/photo-1564466809058-bf4114d55352?w=300",
        "https://images.unsplash.com/photo-1585336261026-41ff34638799?w=300",
        "https://images.unsplash.com/photo-1585792180666-f7347c490ee2?w=300",
    ],
    "landscape": [
        "https://images.unsplash.com/photo-1464822759023-fed622ff2c3b?w=300",
        "https://images.unsplash.com/photo-1507525428034-b723cf961d3e?w=300",
        "https://images.unsplash.com/photo-1470071459604-3b5ec3a7fe05?w=300",
        "https://images.unsplash.com/photo-1447752875215-b2761acb3c5d?w=300",
        "https://images.unsplash.com/photo-1519681393784-d120267933ba?w=300",
        "https://images.unsplash.com/photo-1506744038136-46273834b3fb?w=300",
        "https://images.unsplash.com/photo-1472214103451-9374bd1c798e?w=300",
        "https://images.unsplash.com/photo-1434725039720-aaad6dd32dfe?w=300",
        "https://images.unsplash.com/photo-1469474968028-56623f02e42e?w=300",
        "https://images.unsplash.com/photo-1426604966848-d7adac402bff?w=300",
        "https://images.unsplash.com/photo-1473448912268-2022ce9509d8?w=300",
        "https://images.unsplash.com/photo-1501785888041-af3ef285b470?w=300",
        "https://images.unsplash.com/photo-1497436072909-60f360e1d4b1?w=300",
        "https://images.unsplash.com/photo-1511497584788-87676104235f?w=300",
        "https://images.unsplash.com/photo-1505765050516-f72dcac9c60e?w=300",
    ],
}


def download_image(url, timeout=6):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
            img = Image.open(io.BytesIO(data)).convert("RGB").resize(IMAGE_SIZE)
            return img
    except Exception:
        return None


def generate_synthetic_negatives():
    """Generate blank, monochrome, noise, and geometric synthetic images."""
    synthetics = []
    # Solid colors
    for color in [(255, 255, 255), (0, 0, 0), (128, 128, 128), (240, 240, 240), (20, 20, 20), (255, 0, 0), (0, 0, 255)]:
        synthetics.append(Image.new("RGB", IMAGE_SIZE, color))
    # Random uniform noise
    for _ in range(5):
        noise = np.random.randint(0, 256, (IMAGE_SIZE[1], IMAGE_SIZE[0], 3), dtype=np.uint8)
        synthetics.append(Image.fromarray(noise))
    # Gradients & shapes
    for _ in range(5):
        img = Image.new("RGB", IMAGE_SIZE, (220, 220, 220))
        draw = ImageDraw.Draw(img)
        draw.rectangle([20, 20, 200, 200], fill=(70, 70, 70), outline=(0, 0, 0))
        draw.text((40, 100), "TEST DOCUMENT TEXT", fill=(255, 255, 255))
        synthetics.append(img)
    return synthetics


def add_hand_augmentation(image):
    """
    Simulate a person's hand or fingers holding a leaf,
    ensuring leaves held by hand are recognized as valid plant leaves.
    """
    img = image.copy()
    draw = ImageDraw.Draw(img)
    # Realistic skin tone colors
    skin_tones = [
        (224, 172, 105),
        (241, 194, 125),
        (255, 219, 172),
        (198, 134, 66),
        (141, 85, 36),
    ]
    skin = random.choice(skin_tones)
    # Draw 1 or 2 fingers holding the leaf near the bottom or corner
    finger_w = random.randint(25, 45)
    finger_h = random.randint(70, 110)
    corner = random.choice(["bottom", "bottom_left", "bottom_right"])
    if corner == "bottom":
        draw.rounded_rectangle([95, 224 - finger_h, 95 + finger_w, 224], radius=12, fill=skin)
    elif corner == "bottom_left":
        draw.rounded_rectangle([0, 224 - finger_h, finger_w, 224], radius=12, fill=skin)
    else:
        draw.rounded_rectangle([224 - finger_w, 224 - finger_h, 224, 224], radius=12, fill=skin)
    return img


def load_dataset():
    print("Loading positive leaf images from PlantVillage...")
    classes = [d for d in os.listdir(DATA_DIR) if os.path.isdir(DATA_DIR / d)]
    print(f"Found {len(classes)} PlantVillage classes.")

    positive_images = []
    # Sample 10 images from each of the 38 classes (both healthy and diseased)
    for c in classes:
        files = glob.glob(str(DATA_DIR / c / "*.JPG")) + glob.glob(str(DATA_DIR / c / "*.jpg"))
        sampled = random.sample(files, min(10, len(files)))
        for f in sampled:
            try:
                img = Image.open(f).convert("RGB").resize(IMAGE_SIZE)
                positive_images.append(img)
            except Exception:
                pass

    print(f"Loaded {len(positive_images)} real plant leaf images.")

    # Generate 60 augmented hand-held leaf images
    hand_augmented = []
    for img in random.sample(positive_images, min(60, len(positive_images))):
        hand_augmented.append(add_hand_augmentation(img))
    positive_images.extend(hand_augmented)
    print(f"Total positive images (including hand-held): {len(positive_images)}")

    # Collect negative images
    print("Collecting negative images across required categories...")
    negative_images = []
    for category, urls in NEGATIVE_URLS.items():
        count = 0
        for u in urls:
            img = download_image(u)
            if img is not None:
                negative_images.append(img)
                count += 1
        print(f"  Category '{category}': {count} images downloaded.")

    # Add synthetic negatives
    synthetics = generate_synthetic_negatives()
    negative_images.extend(synthetics)
    print(f"Total negative images: {len(negative_images)}")

    return positive_images, negative_images


def train_validator():
    positive_images, negative_images = load_dataset()

    X_imgs = positive_images + negative_images
    y = np.array([1.0] * len(positive_images) + [0.0] * len(negative_images), dtype=np.float32)

    # Convert to numpy array
    X = np.zeros((len(X_imgs), 224, 224, 3), dtype=np.float32)
    for i, img in enumerate(X_imgs):
        X[i] = np.array(img, dtype=np.float32)

    # Preprocess with MobileNetV2 preprocessing
    X_pre = tf.keras.applications.mobilenet_v2.preprocess_input(X)

    # Shuffle dataset
    indices = np.arange(len(y))
    np.random.shuffle(indices)
    X_pre = X_pre[indices]
    y = y[indices]

    # Split into train (80%) and validation (20%)
    split_idx = int(len(y) * 0.8)
    X_train, X_val = X_pre[:split_idx], X_pre[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

    print(f"Dataset split: Train={len(y_train)} (pos={np.sum(y_train==1)}, neg={np.sum(y_train==0)}), "
          f"Val={len(y_val)} (pos={np.sum(y_val==1)}, neg={np.sum(y_val==0)})")

    # Load MobileNetV2 feature extractor
    print("Loading MobileNetV2 backbone...")
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    # Extract features for fast training
    print("Extracting features...")
    feat_train = base_model.predict(X_train, batch_size=32, verbose=1)
    feat_train = tf.keras.layers.GlobalAveragePooling2D()(feat_train).numpy()

    feat_val = base_model.predict(X_val, batch_size=32, verbose=1)
    feat_val = tf.keras.layers.GlobalAveragePooling2D()(feat_val).numpy()

    # Build classification head
    print("Training classification head...")
    head = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(1280,)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])

    head.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    history = head.fit(
        feat_train, y_train,
        validation_data=(feat_val, y_val),
        epochs=15,
        batch_size=16,
        verbose=1
    )

    # Evaluate
    val_loss, val_acc = head.evaluate(feat_val, y_val, verbose=0)
    print(f"\nFinal Validation Accuracy: {val_acc * 100:.2f}%, Loss: {val_loss:.4f}")

    # Build full end-to-end model for simple loading
    print("Assembling end-to-end validator model...")
    inputs = tf.keras.Input(shape=(224, 224, 3), name="input_image")
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    outputs = head(x)
    full_model = tf.keras.Model(inputs=inputs, outputs=outputs, name="LeafLens_LeafValidator")

    # Save model
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    full_model.save(OUTPUT_MODEL_PATH)
    print(f"Validator model saved successfully to: {OUTPUT_MODEL_PATH}")
    print(f"Model file size: {OUTPUT_MODEL_PATH.stat().st_size / (1024*1024):.2f} MB")

    # Save metrics
    metrics = {
        "validation_accuracy": float(val_acc),
        "validation_loss": float(val_loss),
        "train_samples": len(y_train),
        "val_samples": len(y_val),
        "positive_samples": len(positive_images),
        "negative_samples": len(negative_images),
        "model_path": str(OUTPUT_MODEL_PATH.name),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return full_model


if __name__ == "__main__":
    train_validator()
