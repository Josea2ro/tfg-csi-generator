import os
import torch
from torchvision import transforms
from PIL import Image
from transformers import ViTForImageClassification

                          
DIR_SINTETICO = '../../modelos/dataset_sintetico/imagenes_csi'
MODELO_VIT_PATH = '../../modelos/vit_csi_movimiento2.pth'                               

                                              
LABEL_MAP = {
    1: 0, 2: 0, 3: 0, 8: 0, 10: 0,                                   
    4: 1, 5: 1, 6: 1, 7: 1, 9: 1, 11: 1, 12: 1                       
}

                                                                    
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

                                 
device = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
print(f"Cargando el Juez (ViT) en el dispositivo: {device}")

                              
modelo_vit = ViTForImageClassification.from_pretrained(
    'google/vit-base-patch16-224-in21k',
    num_labels=2,
    id2label={0: "SIN MOVIMIENTO", 1: "CON MOVIMIENTO"},
    label2id={"SIN MOVIMIENTO": 0, "CON MOVIMIENTO": 1}
)

                                    
modelo_vit.load_state_dict(torch.load(MODELO_VIT_PATH, map_location=device, weights_only=True))
modelo_vit.to(device)
modelo_vit.eval()                                                

                                             
print("\n--- Iniciando Evaluación Cruzada ---")

resultados_por_escenario = {}
total_aciertos = 0
total_imagenes = 0

with torch.no_grad():
                                                      
    for folder_name in sorted(os.listdir(DIR_SINTETICO)):
        if not folder_name.startswith('escenario_'):
            continue
            
        escenario_id = int(folder_name.split('_')[1])
        etiqueta_real = LABEL_MAP.get(escenario_id)
        
        if etiqueta_real is None:
            continue
            
        folder_path = os.path.join(DIR_SINTETICO, folder_name)
        imagenes = [f for f in os.listdir(folder_path) if f.endswith('.png')]
        
        if not imagenes:
            continue
            
        print(f"\nEvaluando Escenario {escenario_id} (Esperado: {'CON MOVIMIENTO' if etiqueta_real == 1 else 'SIN MOVIMIENTO'})")
        
        aciertos_escenario = 0
        total_escenario = len(imagenes)
        
        for img_name in imagenes:
            img_path = os.path.join(folder_path, img_name)
                                                                                                                       
            imagen = Image.open(img_path).convert('RGB')
            tensor_img = transform(imagen).unsqueeze(0).to(device)                            
        
            outputs = modelo_vit(tensor_img)
            _, prediccion = torch.max(outputs.logits, 1)
            
            if prediccion.item() == etiqueta_real:
                aciertos_escenario += 1
                total_aciertos += 1
                
            total_imagenes += 1
            
                                    
        precision_escenario = (aciertos_escenario / total_escenario) * 100
        print(f"  -> Aciertos: {aciertos_escenario}/{total_escenario} ({precision_escenario:.2f}%)")
        resultados_por_escenario[escenario_id] = precision_escenario

if total_imagenes > 0:
    precision_global = (total_aciertos / total_imagenes) * 100
    print("\n" + "="*50)
    print("RESULTADO FINAL DE LA VALIDACIÓN")
    print("="*50)
    print(f"Imágenes sintéticas evaluadas: {total_imagenes}")
    print(f"Aciertos totales: {total_aciertos}")
    print(f"Precisión Global: {precision_global:.2f}%")
    
else:
    print("No se encontraron imágenes en el dataset sintético.")