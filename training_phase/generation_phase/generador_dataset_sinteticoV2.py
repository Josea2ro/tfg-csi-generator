import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

                          
ESCENARIOS = [9, 11, 12]
INPUT_RSSI_DIR = '../../modelos/dataset_preprocesado/ventanas_rssi'
OUTPUT_BASE_DIR = '../../modelos/dataset_sintetico'
os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)

                                        
class Generador(nn.Module):
    def __init__(self):
        super(Generador, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(60, 256), nn.ReLU(True),
            nn.Linear(256, 128 * 8 * 8), nn.ReLU(True)
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),  nn.BatchNorm2d(32), nn.ReLU(True),
            nn.ConvTranspose2d(32, 16, 4, 2, 1),  nn.BatchNorm2d(16), nn.ReLU(True),
            nn.ConvTranspose2d(16, 1, 4, 2, 1),   nn.Sigmoid() 
        )

    def forward(self, x):
        x = self.fc(x)
        x = x.view(-1, 128, 8, 8)
        return self.decoder(x)

                        
device = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
modelo = Generador().to(device)
modelo.load_state_dict(torch.load('../generator-model/gan_generador_v6_mac.pth', map_location=device, weights_only=True))
modelo.eval() 

                                                     
print("\n--- Iniciando Fábrica de Imágenes Sintéticas V2 ---")
total_generadas = 0

with torch.no_grad():
    for esc in ESCENARIOS:
        rssi_dir = os.path.join(INPUT_RSSI_DIR, f'escenario_{esc}')
        output_dir = os.path.join(OUTPUT_BASE_DIR, 'imagenes_csi', f'escenario_{esc}')
        os.makedirs(output_dir, exist_ok=True)
        
        if not os.path.exists(rssi_dir): continue
            
        archivos_rssi = [f for f in os.listdir(rssi_dir) if f.endswith('.npy')]
        print(f"Procesando Escenario {esc}... ({len(archivos_rssi)} archivos)")
        
        for archivo in archivos_rssi:
            rssi_path = os.path.join(rssi_dir, archivo)
            rssi_data = np.load(rssi_path)
            rssi_data = (rssi_data + 100) / 100.0 
            rssi_tensor = torch.tensor(rssi_data, dtype=torch.float32).unsqueeze(0).to(device)
            
            csi_falso = modelo(rssi_tensor)                                
            img_array = csi_falso.squeeze().cpu().numpy()
                                                                               
            min_val = img_array.min()
            max_val = img_array.max()
            if max_val - min_val != 0:
                img_array = (img_array - min_val) / (max_val - min_val)
            
            nombre_imagen = archivo.replace('_rssi_', '_img_').replace('.npy', '.png')
            ruta_imagen = os.path.join(output_dir, nombre_imagen)            
                                                                          
            plt.imsave(ruta_imagen, img_array, cmap='gray')
            total_generadas += 1

print(f"\nSe han generado {total_generadas} imágenes.")