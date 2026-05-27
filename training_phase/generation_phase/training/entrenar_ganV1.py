import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.utils as vutils
from PIL import Image
import numpy as np

                          
BASE_DIR = '../../modelos/dataset_preprocesado'
ESCENARIOS = [4, 5, 6, 7]                                      
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 2e-4                                            

OUTPUT_SAMPLES_DIR = 'muestras_generadas'
os.makedirs(OUTPUT_SAMPLES_DIR, exist_ok=True)

                                                
class RssiCsiDataset(Dataset):
    def __init__(self, base_dir, escenarios, transform=None):
        self.base_dir = base_dir
        self.transform = transform
        self.pares = []  
                                                                    
        for esc in escenarios:
            rssi_dir = os.path.join(base_dir, 'ventanas_rssi', f'escenario_{esc}')
            img_dir = os.path.join(base_dir, 'imagenes_csi2', f'escenario_{esc}')
            
            if not os.path.exists(rssi_dir) or not os.path.exists(img_dir):
                continue
                
            for rssi_file in os.listdir(rssi_dir):
                if rssi_file.endswith('.npy'):
                                                                       
                    img_file = rssi_file.replace('_rssi_', '_img_').replace('.npy', '.png')
                    img_path = os.path.join(img_dir, img_file)
                    
                    if os.path.exists(img_path):
                        self.pares.append({
                            'rssi': os.path.join(rssi_dir, rssi_file),
                            'img': img_path
                        })

    def __len__(self):
        return len(self.pares)

    def __getitem__(self, idx):
                                              
        rssi_path = self.pares[idx]['rssi']
        rssi_data = np.load(rssi_path)
                                                                    
        rssi_data = (rssi_data + 100) / 100.0 
        rssi_tensor = torch.tensor(rssi_data, dtype=torch.float32)
        
                                    
        img_path = self.pares[idx]['img']
        image = Image.open(img_path).convert('L')                                          
        
        if self.transform:
            image = self.transform(image)
            
        return rssi_tensor, image
                                                              
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),                                  
])

                                           
class GeneradorRssiCsi(nn.Module):
    def __init__(self):
        super(GeneradorRssiCsi, self).__init__()
                                                                                                   
        self.fc = nn.Sequential(
            nn.Linear(60, 256),
            nn.ReLU(True),
            nn.Linear(256, 128 * 8 * 8),
            nn.ReLU(True)
        )
                                                                                                    
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),           
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),            
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),            
            nn.BatchNorm2d(16),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(16, 1, kernel_size=4, stride=2, padding=1),                              
            nn.Sigmoid()                                                             
        )

    def forward(self, x):
        x = self.fc(x)
        x = x.view(-1, 128, 8, 8)                                                            
        x = self.decoder(x)
        return x

                        
dataset = RssiCsiDataset(BASE_DIR, ESCENARIOS, transform)
print(f"Total de parejas (RSSI -> CSI) encontradas: {len(dataset)}")

dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

device = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
print(f"Dispositivo de entrenamiento: {device}")

modelo = GeneradorRssiCsi().to(device)
optimizer = torch.optim.Adam(modelo.parameters(), lr=LEARNING_RATE)

                                                                                    
criterion = nn.MSELoss() 

                                   
print("\n--- Iniciando el Entrenamiento del Generador ---")

for epoch in range(EPOCHS):
    modelo.train()
    total_loss = 0
    
    for batch_idx, (rssi, csi_real) in enumerate(dataloader):
        rssi, csi_real = rssi.to(device), csi_real.to(device)
                             
        csi_sintetico = modelo(rssi)            
        loss = criterion(csi_sintetico, csi_real)        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    avg_loss = total_loss / len(dataloader)
    print(f"Época [{epoch+1}/{EPOCHS}] | Error (MSE Loss): {avg_loss:.6f}")
         
                                                                                         
    if (epoch + 1) % 2 == 0 or epoch == 0:
        modelo.eval()
        with torch.no_grad():
                                                       
            rssi_muestra = rssi[:4]
            csi_real_muestra = csi_real[:4]
            csi_generado = modelo(rssi_muestra)
            
                                                              
            comparativa = torch.cat([csi_real_muestra, csi_generado], dim=0)
            img_path = os.path.join(OUTPUT_SAMPLES_DIR, f'epoca_{epoch+1:02d}.png')
            vutils.save_image(comparativa, img_path, nrow=4, normalize=False)

                          
torch.save(modelo.state_dict(), 'gan_v1.pth')
print("\nModelo guardado como 'gan_v1.pth'")
