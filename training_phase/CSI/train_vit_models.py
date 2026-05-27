import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from transformers import ViTForImageClassification
from sklearn.model_selection import train_test_split

                          
BASE_DIR = '../imagenes_csi2'
BATCH_SIZE = 16                                                                                   
EPOCHS = 20                                                    
LEARNING_RATE = 5e-5

                                                                             
LABEL_MAP = {
    1: 0, 2: 0, 3: 0, 8: 0, 10: 0,                                
    4: 1, 5: 1, 6: 1, 7: 1, 9: 1, 11: 1, 12: 1                    
}

                                    
class CsiSpectrogramDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
                                                                                                 
        image = Image.open(img_path).convert('RGB') 
        
        if self.transform:
            image = self.transform(image)
            
        return image, torch.tensor(label, dtype=torch.long)

def load_data(base_dir):
    all_paths = []
    all_labels = []
    
    for folder_name in os.listdir(base_dir):
        if folder_name.startswith('escenario_'):
                                                                        
            escenario_id = int(folder_name.split('_')[1])
            label = LABEL_MAP.get(escenario_id)
            
            if label is not None:
                folder_path = os.path.join(base_dir, folder_name)
                for file_name in os.listdir(folder_path):
                    if file_name.endswith('.png'):
                        all_paths.append(os.path.join(folder_path, file_name))
                        all_labels.append(label)
                        
    return all_paths, all_labels

                                                                                                             
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

                                             
print("Cargando rutas de imágenes...")
paths, labels = load_data(BASE_DIR)
print(f"Total de imágenes encontradas: {len(paths)}")

                                                
train_paths, test_paths, train_labels, test_labels = train_test_split(
    paths, labels, test_size=0.2, random_state=42, stratify=labels
)

train_dataset = CsiSpectrogramDataset(train_paths, train_labels, transform)
test_dataset = CsiSpectrogramDataset(test_paths, test_labels, transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

                                  
print("Descargando/Cargando el modelo ViT base...")
device = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
print(f"Usando dispositivo de cálculo: {device}")

model = ViTForImageClassification.from_pretrained(
    'google/vit-base-patch16-224-in21k',
    num_labels=2,
    id2label={0: "SIN MOVIMIENTO", 1: "CON MOVIMIENTO"},
    label2id={"SIN MOVIMIENTO": 0, "CON MOVIMIENTO": 1}
)
model.to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
loss_fn = nn.CrossEntropyLoss()

                                   
print("\n--- ¡Comienza el entrenamiento! ---")
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    correct_train = 0
    total_train = 0
    
    for batch_idx, (images, targets) in enumerate(train_loader):
        images, targets = images.to(device), targets.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs.logits, targets)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()                             
        _, predicted = torch.max(outputs.logits, 1)
        total_train += targets.size(0)
        correct_train += (predicted == targets).sum().item()
        
        if batch_idx % 10 == 0:
            print(f"Época [{epoch+1}/{EPOCHS}] | Lote {batch_idx}/{len(train_loader)} | Pérdida: {loss.item():.4f}")

    train_acc = 100 * correct_train / total_train
    print(f"--- Fin Época {epoch+1} | Precisión Entrenamiento: {train_acc:.2f}% ---")

                                         
print("\n--- Evaluando modelo con datos nunca vistos (Test Set) ---")
model.eval()
correct_test = 0
total_test = 0

with torch.no_grad():
    for images, targets in test_loader:
        images, targets = images.to(device), targets.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.logits, 1)
        total_test += targets.size(0)
        correct_test += (predicted == targets).sum().item()

test_acc = 100 * correct_test / total_test
print(f"Precisión Final del Modelo: {test_acc:.2f}%")
                                                     
torch.save(model.state_dict(), 'vit_csi_movimiento2.pth')
print("Modelo guardado como 'vit_csi_movimiento2.pth'")