import gradio as gr
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# 1. Load the Model Architecture (Same as training)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.resnet18()
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 5)

# 2. Load your Saved Weights
model.load_state_dict(torch.load("india_medscan_knee_model.pth", map_location=device))
model.eval()

# 3. Define the Prediction Function
labels = ['Grade 0: Healthy', 'Grade 1: Doubtful', 'Grade 2: Mild', 'Grade 3: Moderate', 'Grade 4: Severe']

def predict_knee_oa(img):
    # Prepare the image (Same as preprocessing)
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    
    img = transform(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(img)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        
    # Create a dictionary of results for the UI
    return {labels[i]: float(probabilities[i]) for i in range(5)}

# 4. Build the Gradio Interface
interface = gr.Interface(
    fn=predict_knee_oa,
    inputs=gr.Image(type="pil", label="Upload Knee X-Ray"),
    outputs=gr.Label(num_top_classes=3, label="AI Diagnostic Prediction"),
    title="India-MedScan-3D: Rural Osteoarthritis Screener",
    description="Upload a knee X-ray to get an instant Kellgren-Lawrence (KL) Grade assessment.",
    theme="soft"
)

if __name__ == "__main__":
    interface.launch(share=True)