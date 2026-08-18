"""SageMaker inference handlers for real-time model serving."""

import json
import os
import torch
import torchvision.transforms as transforms
from PIL import Image
import io
import sys

# Add parent directory to path to import models
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models import CustomCNN

CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]


def model_fn(model_dir):
    """Loads the model artifact into memory inside the SageMaker container."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CustomCNN(num_classes=10)
    model_path = os.path.join(model_dir, 'model.pth')
    with open(model_path, 'rb') as f:
        model.load_state_dict(torch.load(f, map_location=device))
    model.to(device)
    model.eval()
    return model


def input_fn(request_body, request_content_type):
    """Deserializes raw HTTP request body into input tensor."""
    if request_content_type in ['application/x-image', 'image/jpeg', 'image/png']:
        img = Image.open(io.BytesIO(request_body)).convert('RGB')
        transform = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        return transform(img).unsqueeze(0)
    elif request_content_type == 'application/json':
        data = json.loads(request_body)
        tensor = torch.tensor(data['inputs'], dtype=torch.float32)
        return tensor
    raise ValueError(f"Unsupported content type: {request_content_type}")


def predict_fn(input_data, model):
    """Executes forward pass and returns top predictions with confidence scores."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with torch.no_grad():
        input_data = input_data.to(device)
        logits = model(input_data)
        probabilities = torch.softmax(logits, dim=1)
        confidences, predicted_classes = torch.max(probabilities, dim=1)
        return {
            'predicted_class': [CLASSES[idx] for idx in predicted_classes.cpu().numpy()],
            'confidence': confidences.cpu().numpy().tolist(),
            'probabilities': probabilities.cpu().numpy().tolist()
        }


def output_fn(prediction, accept):
    """Formats prediction dictionary into JSON HTTP response."""
    if accept == 'application/json':
        return json.dumps(prediction), accept
    raise ValueError(f"Unsupported accept type: {accept}")
