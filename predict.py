import torch
from torchvision import transforms
from PIL import Image
from alexnet_cifar10 import AlexNet  # your training code file

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = AlexNet(num_classes=10)
model.load_state_dict(torch.load("alexnet_cifar10.pth", map_location=device))
model.to(device)
model.eval()

img_path = "./data/images/Dog.jpeg"  # replace with any image
img = Image.open(img_path).convert("RGB")
img_tensor = transform(img).unsqueeze(0).to(device)

with torch.no_grad():
    output = model(img_tensor)
    _, pred = torch.max(output, 1)

print("Predicted class:", classes[pred.item()])
