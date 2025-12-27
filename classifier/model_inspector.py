import torch
import torch.nn as nn
import torchvision.models as models

class TomatoDiseaseClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        resnet = models.resnet50(pretrained=True)
        #resnet = models.resnet101(pretrained=True)
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.avgpool = resnet.avgpool
        # for ResNet 18-34
        # self.fc = nn.Linear(512, num_classes)
        # for ResNet 50, 101, and 152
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

def inspect_model():
    # Load the model state dict
    # for ResNet 18-50
    state_dict = torch.load('ResNet50_model/final_model.pth', map_location='cpu')
    # for ResNet 101-152
    #state_dict = torch.load('tomato_disease_model_restnet_101.pth', map_location='cpu')
    
    
    # Get the number of classes from the final layer
    if 'fc.weight' in state_dict:
        num_classes = state_dict['fc.weight'].size(0)
        print(f"Number of classes in the model: {num_classes}")
    
    # Load the full model to inspect parameters
    model = TomatoDiseaseClassifier(num_classes)
    model.load_state_dict(state_dict)
    
    # Print model structure
    print("\nModel Structure:")
    print(model)
    
    # Print final layer details
    print("\nFinal Layer (fc) Shape:")
    print(f"Weight shape: {model.fc.weight.shape}")
    print(f"Bias shape: {model.fc.bias.shape}")

if __name__ == "__main__":
    inspect_model()