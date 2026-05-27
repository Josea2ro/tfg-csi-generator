import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
import torchvision.utils as vutils
from PIL import Image
import numpy as np
from transformers import ViTForImageClassification
import torch.nn.functional as F
import shutil

                                 
BASE_DIR = '../datasets' 
VIT_PATH = '../vit_csi_movimiento2.pth'

ESCENARIOS = [1, 2, 3, 4, 5, 6, 7, 8, 10] 
BATCH_SIZE = 8
EPOCHS = 40
LR_G = 0.0002
LR_D = 0.0002

LAMBDA_L1 = 100
                                                                   
LAMBDA_VIT = 50 

LABEL_MAP = {
    1: 0, 2: 0, 3: 0, 8: 0, 10: 0,                                   
    4: 1, 5: 1, 6: 1, 7: 1, 9: 1, 11: 1, 12: 1                       
}

OUTPUT_SAMPLES_DIR = '../muestras_gan_v5'
os.makedirs(OUTPUT_SAMPLES_DIR, exist_ok=True)

                             
class RssiCsiDataset(Dataset):
    def __init__(self, base_dir, escenarios, transform=None):
        self.pares = []
        self.labels = []                                                   
        for esc in escenarios:
            clase_real = LABEL_MAP.get(esc)
            if clase_real is None: continue
                
            rssi_dir = os.path.join(base_dir, 'ventanas_rssi', f'escenario_{esc}')
            img_dir = os.path.join(base_dir, 'imagenes_csi2', f'escenario_{esc}')
            
            if not os.path.exists(rssi_dir) or not os.path.exists(img_dir): continue
                
            for rssi_file in os.listdir(rssi_dir):
                if rssi_file.endswith('.npy'):
                    img_file = rssi_file.replace('_rssi_', '_img_').replace('.npy', '.png')
                    img_path = os.path.join(img_dir, img_file)
                    if os.path.exists(img_path):
                        self.pares.append({
                            'rssi': os.path.join(rssi_dir, rssi_file), 
                            'img': img_path,
                            'label': clase_real
                        })
                        self.labels.append(clase_real)
        self.transform = transform

    def __len__(self): return len(self.pares)
    
    def __getitem__(self, idx):
        rssi_data = np.load(self.pares[idx]['rssi'])
        rssi_data = (rssi_data + 100) / 100.0 
        image = Image.open(self.pares[idx]['img']).convert('L')
        if self.transform: image = self.transform(image)
        label = self.pares[idx]['label']
        
        return torch.tensor(rssi_data, dtype=torch.float32), image, torch.tensor(label, dtype=torch.long)

transform_gan = transforms.Compose([transforms.Resize((128, 128)), transforms.ToTensor()])

                                    
class Generador(nn.Module):
    def __init__(self):
        super(Generador, self).__init__()
        self.fc = nn.Sequential(nn.Linear(60, 256), nn.ReLU(True), nn.Linear(256, 128 * 8 * 8), nn.ReLU(True))
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),  nn.BatchNorm2d(32), nn.ReLU(True),
            nn.ConvTranspose2d(32, 16, 4, 2, 1),  nn.BatchNorm2d(16), nn.ReLU(True),
            nn.ConvTranspose2d(16, 1, 4, 2, 1),   nn.Sigmoid() 
        )
    def forward(self, x):
        x = self.fc(x)
        return self.decoder(x.view(-1, 128, 8, 8))

class DiscriminadorCondicional(nn.Module):
    def __init__(self):
        super(DiscriminadorCondicional, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(16, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten()
        )
        self.fc = nn.Sequential(
            nn.Linear(8192 + 60, 512), nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 1), nn.Sigmoid()
        )

    def forward(self, img, rssi):
        features_img = self.cnn(img)
        combinacion = torch.cat([features_img, rssi], dim=1)
        return self.fc(combinacion)

                        
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
dataset = RssiCsiDataset(BASE_DIR, ESCENARIOS, transform_gan)
print(f"--- ¡Dataset cargado! Se encontraron {len(dataset)} pares en total ---")

                                                                  
class_counts = [dataset.labels.count(0), dataset.labels.count(1)]
print(f"  -> Clase 0 (Sin Movimiento): {class_counts[0]}")
print(f"  -> Clase 1 (Con Movimiento): {class_counts[1]}")

                                                      
weights = [1.0 / class_counts[0] if class_counts[0] > 0 else 0, 
           1.0 / class_counts[1] if class_counts[1] > 0 else 0]
sample_weights = [weights[label] for label in dataset.labels]

                                                                        
sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(dataset), replacement=True)
                                                 
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, sampler=sampler)


netG = Generador().to(device)
netD = DiscriminadorCondicional().to(device) 

print("Cargando al ViT Profesor...")
netViT = ViTForImageClassification.from_pretrained('google/vit-base-patch16-224-in21k', num_labels=2)
netViT.load_state_dict(torch.load(VIT_PATH, map_location=device, weights_only=True))
netViT.to(device)
netViT.eval()
for param in netViT.parameters(): param.requires_grad = False 

criterion_GAN = nn.BCELoss()
criterion_L1 = nn.L1Loss() 
criterion_ViT = nn.CrossEntropyLoss()

optimizerG = torch.optim.Adam(netG.parameters(), lr=LR_G, betas=(0.5, 0.999))
optimizerD = torch.optim.Adam(netD.parameters(), lr=LR_D, betas=(0.5, 0.999))

                                   
print("\n--- Iniciando Entrenamiento V5 (Balanceado y Severo) ---")

for epoch in range(EPOCHS):
    for i, (rssi, csi_real, etiqueta_real_mov) in enumerate(dataloader):
        rssi = rssi.to(device)
        csi_real = csi_real.to(device)
        etiqueta_real_mov = etiqueta_real_mov.to(device)
        b_size = csi_real.size(0)

        etiqueta_gan_real = torch.ones((b_size, 1), device=device)
        etiqueta_gan_falsa = torch.zeros((b_size, 1), device=device)
                                                  
        netD.zero_grad()
        errD_real = criterion_GAN(netD(csi_real, rssi), etiqueta_gan_real)
        csi_falso = netG(rssi)
        errD_falso = criterion_GAN(netD(csi_falso.detach(), rssi), etiqueta_gan_falsa)
        errD = errD_real + errD_falso
        errD.backward()
        optimizerD.step()                          
        netG.zero_grad()
        errG_GAN = criterion_GAN(netD(csi_falso, rssi), etiqueta_gan_real)
        errG_L1 = criterion_L1(csi_falso, csi_real)
                                
        csi_falso_rgb = csi_falso.repeat(1, 3, 1, 1) 
        csi_falso_resized = F.interpolate(csi_falso_rgb, size=(224, 224), mode='bilinear', align_corners=False)
        csi_falso_vit_ready = (csi_falso_resized - 0.5) / 0.5 
        
        outputs_vit = netViT(csi_falso_vit_ready)
        errG_ViT = criterion_ViT(outputs_vit.logits, etiqueta_real_mov)
        
        errG = errG_GAN + (LAMBDA_L1 * errG_L1) + (LAMBDA_VIT * errG_ViT)
        errG.backward()
        optimizerG.step()
        
        if i % 30 == 0:
            print(f"  -> Lote [{i}/{len(dataloader)}] | D_Loss: {errD.item():.4f} | G_Loss: {errG.item():.4f} | ViT_Penalty: {errG_ViT.item():.4f}")

    print(f"Época [{epoch+1}/{EPOCHS}] Completada | D_Loss: {errD.item():.4f} | G_Loss: {errG.item():.4f} | ViT_Penalty: {errG_ViT.item():.4f}")
    
    if (epoch + 1) % 2 == 0 or epoch == 0:
        with torch.no_grad():
            comparativa = torch.cat([csi_real[:4], netG(rssi[:4])], dim=0)
            vutils.save_image(comparativa, os.path.join(OUTPUT_SAMPLES_DIR, f'gan_v5_ep_{epoch+1:02d}.png'), nrow=4, normalize=False)

                                                   
modelo_final_path = '../gan_v5.pth'
torch.save(netG.state_dict(), modelo_final_path)
print(f"\nModelo guardado como '{modelo_final_path}'")
