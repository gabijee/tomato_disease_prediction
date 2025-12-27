# classifier/views.py
import torch
import torchvision.transforms as transforms
from PIL import Image
from django.shortcuts import render
from django.conf import settings
from django.core.files.storage import FileSystemStorage
import torch.nn as nn
import torchvision.models as models

class TomatoDiseaseClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        # resnet = models.resnet101(pretrained=True)
        resnet = models.resnet50(pretrained=True)
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.avgpool = resnet.avgpool
        #self.fc = nn.Linear(512, num_classes)
        self.fc = nn.Linear(2048, num_classes)
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

def upload_image(request):
    """View function for the image upload page"""
    return render(request, 'classifier/upload.html')

def predict_disease(request):
    if request.method == 'POST' and request.FILES['image']:
        # Save uploaded image
        fs = FileSystemStorage()
        image_file = request.FILES['image']
        filename = fs.save(image_file.name, image_file)
        image_path = fs.path(filename)
        
        # Load and preprocess image
        image = Image.open(image_path)
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        image_tensor = transform(image).unsqueeze(0)
        
        # Load model
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = TomatoDiseaseClassifier(num_classes=len(settings.DISEASE_CLASSES))
        # model.load_state_dict(torch.load('tomato_disease_model2.pth', map_location=device))
        # model.load_state_dict(torch.load('tomato_disease_model_restnet_101.pth', map_location=device))
        model.load_state_dict(torch.load('ResNet50_model/final_model.pth', map_location=device))
        model.eval()
        
        # Make prediction
        with torch.no_grad():
            outputs = model(image_tensor)
            _, predicted = torch.max(outputs, 1)
            disease = settings.DISEASE_CLASSES[predicted.item()]
            confidence = torch.nn.functional.softmax(outputs, dim=1)[0] * 100
            confidence = confidence[predicted].item()

            # Get treatment recommendation
            # treatment = settings.TREATMENT_RECOMMENDATIONS.get(disease, "No recommendation available.")
            
            recommendation = settings.TREATMENT_RECOMMENDATIONS.get(disease, {})
            cause = recommendation.get('Cause', "Cause information not available.")
            treatment = recommendation.get('Treatment', "No treatment recommendation available.")
        
        # Clean up
        #fs.delete(filename)
        
        context = {
            'disease': disease,
            'confidence': f"{confidence:.2f}%",
            'cause': cause,
            'treatment': treatment,
            'image_url': fs.url(filename)
        }
        return render(request, 'classifier/result.html', context)
    
    return render(request, 'classifier/upload.html')
