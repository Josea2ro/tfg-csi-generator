import os
import torch
import torch.nn as nn
import numpy as np
from transformers import ViTForImageClassification
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import torchvision.utils as vutils

                          
MAC_DIR = '../datasets/rssi_window/TRAIN'                                
MODELO_GAN_PATH = '../models/gan_generador_v6_mac.pth'
MODELO_VIT_PATH = '../models/vit_csi_movimiento2.pth'                                            
OUTPUT_IMG_DIR = '../datasets/imagenes_generadas_tesis'
os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))

                           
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

print("Cargando Generador V6...")
netG = Generador().to(device)
netG.load_state_dict(torch.load(MODELO_GAN_PATH, map_location=device, weights_only=True))
netG.eval()

print("Cargando ViT...")
netViT = ViTForImageClassification.from_pretrained('google/vit-base-patch16-224-in21k', num_labels=2)
netViT.load_state_dict(torch.load(MODELO_VIT_PATH, map_location=device, weights_only=True))
netViT.to(device)
netViT.eval()

                               
print("\n--- Iniciando Evaluación ---")

categorias_mac = {'sin_movimiento': 0, 'movimiento': 1}

y_true = []
y_pred = []

with torch.no_grad():
    for cat_folder, clase_real in categorias_mac.items():
        ruta_cat = os.path.join(MAC_DIR, cat_folder)
        if not os.path.exists(ruta_cat): continue
            
        for subcarpeta in os.listdir(ruta_cat):
            ruta_sub = os.path.join(ruta_cat, subcarpeta)
            ruta_ventanas = os.path.join(ruta_sub, 'ventanas_npy_interpoladas')
            
            if not os.path.exists(ruta_ventanas) or not os.path.isdir(ruta_ventanas): continue
                
            archivos_npy = [f for f in os.listdir(ruta_ventanas) if f.endswith('.npy')]
            if len(archivos_npy) == 0: continue
            
                                                                          
            ruta_guardado_img = os.path.join(OUTPUT_IMG_DIR, subcarpeta)
            os.makedirs(ruta_guardado_img, exist_ok=True)
                
            aciertos_escenario = 0
            
            for npy_file in archivos_npy:
                                              
                rssi_data = np.load(os.path.join(ruta_ventanas, npy_file))                               
                media_rssi = np.mean(rssi_data)
                fluctuaciones = rssi_data - media_rssi
                if np.max(rssi_data) - np.min(rssi_data) < 0.5:
                    rssi_amplificado = rssi_data 
                else:
                    FACTOR_AMPLIFICACION = 12.0 
                    rssi_amplificado = media_rssi + (fluctuaciones * FACTOR_AMPLIFICACION)
                
                rssi_amplificado = np.clip(rssi_amplificado, -100, 0)       
                rssi_norm = (rssi_amplificado + 100) / 100.0 
                rssi_tensor = torch.tensor(rssi_norm, dtype=torch.float32).unsqueeze(0).to(device)                              
                csi_falso = netG(rssi_tensor)                           
                csi_falso_rgb = csi_falso.repeat(1, 3, 1, 1) 
                csi_vit_ready = (F.interpolate(csi_falso_rgb, size=(224, 224), mode='bilinear', align_corners=False) - 0.5) / 0.5 
                
                outputs = netViT(csi_vit_ready)
                _, prediccion = torch.max(outputs.logits, 1)
                
                clase_predicha = prediccion.item()                                                                           
                resultado_texto = "ACIERTO" if clase_predicha == clase_real else "FALLO"
                nombre_imagen = f"{resultado_texto}_Real{clase_real}_Pred{clase_predicha}_{npy_file.replace('.npy', '.png')}"
                
                vutils.save_image(csi_falso, os.path.join(ruta_guardado_img, nombre_imagen), normalize=False)
                
                                            
                y_true.append(clase_real)
                y_pred.append(clase_predicha)
                
                if clase_predicha == clase_real:
                    aciertos_escenario += 1
                
                                                          
            porcentaje = (aciertos_escenario / len(archivos_npy)) * 100
            etiqueta_texto = "CON MOVIMIENTO" if clase_real == 1 else "SIN MOVIMIENTO"
            print(f"\nEvaluando: {subcarpeta} (Esperado: {etiqueta_texto})")
            print(f"  -> Aciertos: {aciertos_escenario}/{len(archivos_npy)} ({porcentaje:.2f}%)")

                                                 
acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
cm = confusion_matrix(y_true, y_pred)

print("\n" + "="*50)
print("RESULTADO FINAL DE LA VALIDACIÓN")
print("="*50)
print(f"Ventanas evaluadas: {len(y_true)}")
print(f"Aciertos totales:   {sum(1 for x, y in zip(y_true, y_pred) if x == y)}")
print("-" * 50)
print(f"➤ Accuracy (Precisión Global): {acc*100:.2f}%")
print(f"➤ Precision (Fiabilidad Mov):  {prec*100:.2f}%")
print(f"➤ Recall (Detección Mov):      {rec*100:.2f}%")
print(f"➤ F1-Score:                    {f1*100:.2f}%")
print("-" * 50)
print("Matriz de Confusión:")
print(f"Verdaderos Negativos (Quieto acertado): {cm[0][0]}")
print(f"Falsos Positivos (Fantasma detectado):  {cm[0][1]}")
print(f"Falsos Negativos (Movimiento perdido):  {cm[1][0]}")
print(f"Verdaderos Positivos (Mov acertado):    {cm[1][1]}")
print("="*50)
print(f"\nLas imágenes han sido guardadas en la carpeta '{OUTPUT_IMG_DIR}'!")