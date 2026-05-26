import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

                       
CSV_FILE = '../datasets/csi/clean/csi_data12_cleaned.csv' 
ESCENARIO_ID = 12                      
WINDOW_SIZE = 60                                                
STEP_SIZE = 5                                                                                       

BASE_OUTPUT_DIR = '-'
IMG_DIR = os.path.join(BASE_OUTPUT_DIR, 'imagenes_csi2', f'escenario_{ESCENARIO_ID}')
os.makedirs(IMG_DIR, exist_ok=True)

def parse_csi_string(csi_string):
    clean_string = csi_string.strip('[]')
    return np.fromstring(clean_string, sep=',', dtype=float)

def procesar_experimento(csv_path, escenario, window_size, step_size):
    print(f"--- Procesando Escenario {escenario} con Ventana Deslizante ---")
    df = pd.read_csv(csv_path)

    if 'data' not in df.columns:
        print("❌ Error: No se encontró la columna 'data'.")
        return

    csi_series = df['data'].values
    total_filas = len(csi_series)
    
                                                                          
    imagenes_generadas = 0
    for inicio in range(0, total_filas - window_size + 1, step_size):
        fin = inicio + window_size
        bloque_textos = csi_series[inicio:fin]
        
        arrays_ventana = [parse_csi_string(fila) for fila in bloque_textos]
        matriz_csi = np.vstack(arrays_ventana).T
        
        min_val = matriz_csi.min()
        max_val = matriz_csi.max()
        if max_val - min_val != 0:
            matriz_csi = (matriz_csi - min_val) / (max_val - min_val)
            
        img_filename = f"esc_{escenario}_img_{imagenes_generadas:04d}.png"
        img_path = os.path.join(IMG_DIR, img_filename)
        
        plt.imsave(img_path, matriz_csi, cmap='gray')
        imagenes_generadas += 1
        

procesar_experimento(CSV_FILE, ESCENARIO_ID, WINDOW_SIZE, STEP_SIZE)