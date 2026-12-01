"""
LeafLens AI - Leaf Validation Test Suite
Tests validation against:
1. Healthy plant leaf image — accept.
2. Diseased plant leaf image — accept.
3. Person's face/photo — reject.
4. Animal photo — reject.
5. Random object or vehicle — reject.
6. Landscape image without a leaf — reject.
7. Invalid or corrupted image / blank image — show appropriate error.
8. Hand-held leaf image — accept.
"""

import glob
import io
import os
import random
import sys
import unittest
import urllib.request
from pathlib import Path
from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["KERAS_HOME"] = str(ROOT / ".keras")

from src.leaf_validator import (
    validate_leaf_image,
    validate_image_integrity,
    validate_leaf_content,
    get_validator_model,
    USER_WARNING_MESSAGE,
)
from src.train_validator import add_hand_augmentation


class TestLeafValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        print("\n" + "=" * 60)
        print("INITIALIZING LEAFLENS AI VALIDATION TEST SUITE")
        print("=" * 60)
        cls.model = get_validator_model()
        cls.plantvillage_dir = ROOT / "data" / "PlantVillage" / "raw" / "color"

    def fetch_test_image(self, url):
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            return Image.open(io.BytesIO(resp.read())).convert("RGB")

    def test_01_healthy_plant_leaf_accepted(self):
        """Test that healthy plant leaf images from multiple crops are accepted."""
        healthy_classes = [
            "Apple___healthy",
            "Corn_(maize)___healthy",
            "Grape___healthy",
            "Pepper,_bell___healthy",
            "Tomato___healthy",
        ]
        for class_name in healthy_classes:
            folder = self.plantvillage_dir / class_name
            files = list(folder.glob("*.JPG")) + list(folder.glob("*.jpg"))
            self.assertTrue(len(files) > 0, f"No files found for {class_name}")
            sample_file = files[0]
            is_valid, msg, img, details = validate_leaf_image(sample_file, model=self.model)
            print(f"[TEST 1: Healthy Leaf] {class_name}: is_valid={is_valid}, score={details.get('leaf_score', 0):.4f}")
            self.assertTrue(is_valid, f"Healthy leaf rejected: {class_name}")
            self.assertGreaterEqual(details["leaf_score"], 0.50)
            self.assertEqual(msg, "")

    def test_02_diseased_plant_leaf_accepted(self):
        """Test that diseased plant leaf images with varying symptoms are accepted."""
        diseased_classes = [
            "Apple___Apple_scab",
            "Tomato___Late_blight",
            "Corn_(maize)___Common_rust_",
            "Grape___Black_rot",
            "Tomato___Tomato_mosaic_virus",
        ]
        for class_name in diseased_classes:
            folder = self.plantvillage_dir / class_name
            files = list(folder.glob("*.JPG")) + list(folder.glob("*.jpg"))
            self.assertTrue(len(files) > 0, f"No files found for {class_name}")
            sample_file = files[0]
            is_valid, msg, img, details = validate_leaf_image(sample_file, model=self.model)
            print(f"[TEST 2: Diseased Leaf] {class_name}: is_valid={is_valid}, score={details.get('leaf_score', 0):.4f}")
            self.assertTrue(is_valid, f"Diseased leaf rejected: {class_name}")
            self.assertGreaterEqual(details["leaf_score"], 0.50)
            self.assertEqual(msg, "")

    def test_03_hand_held_leaf_accepted(self):
        """Test that a leaf held by a person's hand is accepted."""
        folder = self.plantvillage_dir / "Tomato___Bacterial_spot"
        sample_file = list(folder.glob("*.JPG"))[0]
        base_img = Image.open(sample_file).convert("RGB").resize((224, 224))
        hand_leaf = add_hand_augmentation(base_img)
        is_valid, msg, img, details = validate_leaf_image(hand_leaf, model=self.model)
        print(f"[TEST 3: Hand-held Leaf] Tomato Bacterial spot + hand: is_valid={is_valid}, score={details.get('leaf_score', 0):.4f}")
        self.assertTrue(is_valid, "Valid leaf held by hand was falsely rejected.")
        self.assertGreaterEqual(details["leaf_score"], 0.50)

    def test_04_person_face_rejected(self):
        """Test that photos of human faces/portraits are rejected."""
        url = "https://images.unsplash.com/photo-1544005313-94ddf0286df2?w=300"
        try:
            face_img = self.fetch_test_image(url)
        except Exception as e:
            # Fallback: create synthetic human skin portrait if offline
            face_img = Image.new("RGB", (224, 224), (220, 180, 140))
        is_valid, msg, img, details = validate_leaf_image(face_img, model=self.model)
        print(f"[TEST 4: Person/Face] is_valid={is_valid}, score={details.get('leaf_score', 0):.4f}, msg='{msg}'")
        self.assertFalse(is_valid, "Person face was incorrectly accepted as a leaf.")
        self.assertEqual(msg, USER_WARNING_MESSAGE)
        self.assertLess(details.get("leaf_score", 1.0), 0.50)

    def test_05_animal_photo_rejected(self):
        """Test that animal photos are rejected."""
        url = "https://images.unsplash.com/photo-1543466835-00a7907e9de1?w=300"
        try:
            animal_img = self.fetch_test_image(url)
        except Exception:
            animal_img = Image.new("RGB", (224, 224), (180, 100, 50))
        is_valid, msg, img, details = validate_leaf_image(animal_img, model=self.model)
        print(f"[TEST 5: Animal Photo] is_valid={is_valid}, score={details.get('leaf_score', 0):.4f}, msg='{msg}'")
        self.assertFalse(is_valid, "Animal photo was incorrectly accepted as a leaf.")
        self.assertEqual(msg, USER_WARNING_MESSAGE)
        self.assertLess(details.get("leaf_score", 1.0), 0.50)

    def test_06_random_object_or_vehicle_rejected(self):
        """Test that photos of vehicles and objects are rejected."""
        test_cases = [
            ("Vehicle (Car)", "https://images.unsplash.com/photo-1552519507-da3b142c6e3d?w=300"),
            ("Object (Laptop)", "https://images.unsplash.com/photo-1517336714731-489689fd1ca8?w=300"),
            ("Object (Mug)", "https://images.unsplash.com/photo-1514432324607-a09d9b4aefdd?w=300"),
        ]
        for label, url in test_cases:
            try:
                obj_img = self.fetch_test_image(url)
            except Exception:
                obj_img = Image.new("RGB", (224, 224), (50, 50, 150))
            is_valid, msg, img, details = validate_leaf_image(obj_img, model=self.model)
            print(f"[TEST 6: {label}] is_valid={is_valid}, score={details.get('leaf_score', 0):.4f}, msg='{msg}'")
            self.assertFalse(is_valid, f"{label} was incorrectly accepted as a leaf.")
            self.assertEqual(msg, USER_WARNING_MESSAGE)
            self.assertLess(details.get("leaf_score", 1.0), 0.50)

    def test_07_landscape_without_leaf_rejected(self):
        """Test that landscape images without a leaf are rejected."""
        url = "https://images.unsplash.com/photo-1464822759023-fed622ff2c3b?w=300"
        try:
            landscape_img = self.fetch_test_image(url)
        except Exception:
            landscape_img = Image.new("RGB", (224, 224), (100, 150, 200))
        is_valid, msg, img, details = validate_leaf_image(landscape_img, model=self.model)
        print(f"[TEST 7: Landscape] is_valid={is_valid}, score={details.get('leaf_score', 0):.4f}, msg='{msg}'")
        self.assertFalse(is_valid, "Landscape was incorrectly accepted as a leaf.")
        self.assertEqual(msg, USER_WARNING_MESSAGE)
        self.assertLess(details.get("leaf_score", 1.0), 0.50)

    def test_08_corrupted_and_empty_images(self):
        """Test that corrupted, 0-byte, and invalid format uploads are handled safely."""
        # 1. 0-byte file
        empty_bytes = b""
        is_valid, msg, img, details = validate_leaf_image(empty_bytes)
        print(f"[TEST 8a: Empty 0-byte file] is_valid={is_valid}, msg='{msg}'")
        self.assertFalse(is_valid)
        self.assertIn("empty", msg.lower())

        # 2. Corrupted bytes
        corrupted_bytes = b"NOT_AN_IMAGE_HEADER_CORRUPTED_BYTES_123456789"
        is_valid, msg, img, details = validate_leaf_image(corrupted_bytes)
        print(f"[TEST 8b: Corrupted file] is_valid={is_valid}, msg='{msg}'")
        self.assertFalse(is_valid)
        self.assertIn("decode", msg.lower())

        # 3. Solid blank white image
        blank_img = Image.new("RGB", (224, 224), (255, 255, 255))
        is_valid, msg, img, details = validate_leaf_image(blank_img)
        print(f"[TEST 8c: Solid blank white] is_valid={is_valid}, msg='{msg}'")
        self.assertFalse(is_valid)
        self.assertIn("blank", msg.lower())

        # 4. Tiny image (resolution too low)
        tiny_img = Image.new("RGB", (16, 16), (34, 139, 34))
        is_valid, msg, img, details = validate_leaf_image(tiny_img)
        print(f"[TEST 8d: Tiny 16x16 image] is_valid={is_valid}, msg='{msg}'")
        self.assertFalse(is_valid)
        self.assertIn("too low", msg.lower())


if __name__ == "__main__":
    unittest.main()
