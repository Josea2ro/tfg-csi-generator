import os
import random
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

                          
                                                             
MAC_DIR = '../datasets/mac-rssi-windows/dataset_mac/rssi_window' 
CSI_ESP32_DIR = '../datasets/wifi-csi-rssi-data/Datasets/imagenes_csi2'
VIT_PATH = '../datasets/wifi-csi-rssi-data/vit_csi_movimiento2/vit_csi_movimiento2.pth'
MODELO_GAN_PREVIO = '../datasets/mac-rssi-windows/gan_generador_v5/gan_generador_v5.pth'

BATCH_SIZE = 8
EPOCHS = 40
LR_G = 0.0002
LR_D = 0.0002

                                                                                           
LAMBDA_L1 = 10   
LAMBDA_VIT = 50 

LABEL_MAP_ESP32 = {
    1: 0, 2: 0, 3: 0, 8: 0, 10: 0,                
    4: 1, 5: 1, 6: 1, 7: 1, 9: 1, 11: 1, 12: 1    
}

OUTPUT_SAMPLES_DIR = 'muestras_gan_v6_mac'
os.makedirs(OUTPUT_SAMPLES_DIR, exist_ok=True)

                                                    
class MacHybridDataset(Dataset):
    def __init__(self, mac_dir, csi_dir, transform=None):
        self.pares = []
        self.labels = []
        self.transform = transform
        
                                                                               
        self.csi_pool = {0: [], 1: []}
        for esc, clase in LABEL_MAP_ESP32.items():
            img_dir = os.path.join(csi_dir, f'escenario_{esc}')
            if os.path.exists(img_dir):
                for img_name in os.listdir(img_dir):
                    if img_name.endswith('.png'):
                        self.csi_pool[clase].append(os.path.join(img_dir, img_name))
        
        print(f"Pool CSI ESP32 cargado: {len(self.csi_pool[0])} imágenes Clase 0 | {len(self.csi_pool[1])} imágenes Clase 1")

                                                  
        categorias_mac = {'sin_movimiento': 0, 'movimiento': 1}
        
        for cat_folder, clase_val in categorias_mac.items():
            ruta_cat = os.path.join(mac_dir, cat_folder)
            if not os.path.exists(ruta_cat): continue
                
                                                                                            
            for subcarpeta in os.listdir(ruta_cat):
                ruta_sub = os.path.join(ruta_cat, subcarpeta)
                if not os.path.isdir(ruta_sub): continue 
                                                                               
                ruta_ventanas = os.path.join(ruta_sub, 'ventanas_npy_interpoladas')
                                                                               
                if not os.path.exists(ruta_ventanas) or not os.path.isdir(ruta_ventanas):
                    continue
                                                   
                for npy_file in os.listdir(ruta_ventanas):
                    if npy_file.endswith('.npy'):
                        self.pares.append({
                            'rssi': os.path.join(ruta_ventanas, npy_file),
                            'label': clase_val
                        })
                        self.labels.append(clase_val)

    def __len__(self): return len(self.pares)
    
    def __getitem__(self, idx):
        item = self.pares[idx]
        label = item['label']
        
                                
        rssi_data = np.load(item['rssi'])                                          
        media_rssi = np.mean(rssi_data)
        fluctuaciones = rssi_data - media_rssi
        
                                                                                                                              
        if np.max(rssi_data) - np.min(rssi_data) < 0.5:
            rssi_amplificado = rssi_data                                      
        else:                                                                      
            FACTOR_AMPLIFICACION = 12.0 
            rssi_amplificado = media_rssi + (fluctuaciones * FACTOR_AMPLIFICACION)
        
                                                              
        rssi_amplificado = np.clip(rssi_amplificado, -100, 0)                 
        rssi_norm = (rssi_amplificado + 100) / 100.0 
        rssi_tensor = torch.tensor(rssi_norm, dtype=torch.float32)
                                                     
        csi_path = random.choice(self.csi_pool[label])
        image = Image.open(csi_path).convert('L')
        if self.transform: image = self.transform(image)
            
        return rssi_tensor, image, torch.tensor(label, dtype=torch.long)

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
        return self.decoder(self.fc(x).view(-1, 128, 8, 8))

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
        return self.fc(torch.cat([self.cnn(img), rssi], dim=1))

                        
device = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
dataset = MacHybridDataset(MAC_DIR, CSI_ESP32_DIR, transform_gan)
print(f"--- {len(dataset)} ventanas del Mac listas ---")

                     
class_counts = [dataset.labels.count(0), dataset.labels.count(1)]
print(f"  -> Clase 0 (Sin Mov): {class_counts[0]} | Clase 1 (Con Mov): {class_counts[1]}")
weights = [1.0 / class_counts[0] if class_counts[0] > 0 else 0, 1.0 / class_counts[1] if class_counts[1] > 0 else 0]
sampler = WeightedRandomSampler(weights=[weights[label] for label in dataset.labels], num_samples=len(dataset), replacement=True)

dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, sampler=sampler)

netG = Generador().to(device)
if os.path.exists(MODELO_GAN_PREVIO):
    print("Cargando pesos de V5 como punto de partida (Transfer Learning)...")
    netG.load_state_dict(torch.load(MODELO_GAN_PREVIO, map_location=device, weights_only=True))

netD = DiscriminadorCondicional().to(device) 

print("Cargando ViT...")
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

                                   
print("\n--- Iniciando Entrenamiento V6 ---")

for epoch in range(EPOCHS):
    for i, (rssi, csi_real, etiqueta_real_mov) in enumerate(dataloader):
        rssi, csi_real, etiqueta_real_mov = rssi.to(device), csi_real.to(device), etiqueta_real_mov.to(device)
        b_size = csi_real.size(0)

                                                                       
        etiqueta_gan_real = torch.full((b_size, 1), 0.9, device=device)
        etiqueta_gan_falsa = torch.full((b_size, 1), 0.1, device=device)

                                   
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
        csi_falso_vit_ready = (F.interpolate(csi_falso_rgb, size=(224, 224), mode='bilinear', align_corners=False) - 0.5) / 0.5 
        
        outputs_vit = netViT(csi_falso_vit_ready)
        errG_ViT = criterion_ViT(outputs_vit.logits, etiqueta_real_mov)
        
        errG = errG_GAN + (LAMBDA_L1 * errG_L1) + (LAMBDA_VIT * errG_ViT)
        errG.backward()
        optimizerG.step()
        
        if i % 10 == 0:
            print(f"  -> Lote [{i}/{len(dataloader)}] | D_Loss: {errD.item():.4f} | G_Loss: {errG.item():.4f} | ViT: {errG_ViT.item():.4f}")

    print(f"Época [{epoch+1}/{EPOCHS}] | D: {errD.item():.4f} | G: {errG.item():.4f} | ViT: {errG_ViT.item():.4f}")
    
    if (epoch + 1) % 5 == 0 or epoch == 0:
        with torch.no_grad():
            vutils.save_image(torch.cat([csi_real[:4], netG(rssi[:4])], dim=0), 
                              os.path.join(OUTPUT_SAMPLES_DIR, f'gan_v6_ep_{epoch+1:02d}.png'), nrow=4, normalize=False)

torch.save(netG.state_dict(), 'gan_v6.pth')
print("\nModelo guardado como 'gan_v6.pth'")