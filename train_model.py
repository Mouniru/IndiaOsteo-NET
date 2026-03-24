import torch

import torch.nn as nn

import torch.optim as optim

from torchvision import datasets, transforms, models

from torch.utils.data import DataLoader



# 1. Hardware Check: Use GPU if available (for faster training)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f" Training on: {device}")



# 2. Data Transformations

# We add "Horizontal Flip" to help with that Class Imbalance we saw earlier

data_transforms = transforms.Compose([

    transforms.Grayscale(num_output_channels=3), # ResNet expects 3 channels

    transforms.RandomHorizontalFlip(),

    transforms.ToTensor(),

])



# 3. Load the Sanitized Dataset

train_dir = r"data\India_Rural_Medical_Imaging\Knee\train"

train_data = datasets.ImageFolder(train_dir, transform=data_transforms)

train_loader = DataLoader(train_data, batch_size=32, shuffle=True)



# 4. Load the 3D-ResNet Architecture (Starting with ResNet18 for speed)

model = models.resnet18(pretrained=True)

# Change the last layer to match our 5 KL Grades (0, 1, 2, 3, 4)

num_ftrs = model.fc.in_features

model.fc = nn.Linear(num_ftrs, 5)

model = model.to(device)



print(f" Model initialized. Ready to train on {len(train_data)} images.")

# 5. Define Loss Function and Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 6. Start the Training Loop (Let's do 10 Epochs)
num_epochs = 10
print(f"\n India-MedScan-3D: Starting Training ({num_epochs} Epochs)...")
print("-" * 50)

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for i, (inputs, labels) in enumerate(train_loader):
        inputs, labels = inputs.to(device), labels.to(device)
        
        # Zero the parameter gradients
        optimizer.zero_grad()
        
        # Forward Pass
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        
        # Backward Pass (The AI Learning part)
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        if (i+1) % 50 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}')

    epoch_acc = 100 * correct / total
    print(f' Epoch {epoch+1} Complete. Accuracy: {epoch_acc:.2f}% | Avg Loss: {running_loss/len(train_loader):.4f}')

# 7. Save the "Brain" (The Weights)
torch.save(model.state_dict(), "india_medscan_knee_model.pth")
print("\n Training Complete! Model saved as 'india_medscan_knee_model.pth'")



