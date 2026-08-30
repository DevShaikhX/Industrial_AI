import pytest
from PIL import Image
from src.vision.predict import ImageInspectionPredictor

def test_vision_predictor():
    predictor = ImageInspectionPredictor()
    # Create test image
    img = Image.new("RGB", (224, 224), color=(180, 180, 180))
    res = predictor.predict_image(img)
    
    assert "predicted_condition" in res
    assert "confidence_score" in res
    assert "recommended_action" in res
    assert "is_low_confidence" in res
