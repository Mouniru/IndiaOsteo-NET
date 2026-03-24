import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 1. Setup Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Match the Transformations used in Training (No flipping for testing)
test_transforms = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# 3. Load the TEST Dataset
test_dir = r"data\India_Rural_Medical_Imaging\Knee\test"
test_data = datasets.ImageFolder(test_dir, transform=test_transforms)
test_loader = DataLoader(test_data, batch_size=32, shuffle=False)

# 4. Rebuild the Model Architecture
model = models.resnet18()
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 5)

# 5. Load your Saved "Brain"
model.load_state_dict(torch.load("india_medscan_knee_model.pth"))
model = model.to(device)
model.eval()

print(" India-MedScan-3D: Evaluating on unseen Test Data...")

all_preds = []
all_labels = []

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# 6. Generate the Report
print("\n Classification Report:")
print(classification_report(all_labels, all_preds, target_names=['Grade 0', 'Grade 1', 'Grade 2', 'Grade 3', 'Grade 4']))

# 7. Create Confusion Matrix Visualization
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['G0', 'G1', 'G2', 'G3', 'G4'],
            yticklabels=['G0', 'G1', 'G2', 'G3', 'G4'])
plt.xlabel('Predicted by AI')
plt.ylabel('Actual Clinical Grade')
plt.title('India-MedScan-3D: Clinical Confusion Matrix')
plt.show()