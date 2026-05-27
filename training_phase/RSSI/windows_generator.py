import os
import pandas as pd
import numpy as np

                       
ESCENARIO = "-"                              

                                                                                
MUESTRAS_POR_VENTANA_MAC = 20 
SOLAPAMIENTO = 5                                                     
TAMANO_OBJETIVO_GAN = 60                                          

INPUT_CSV = f"../{ESCENARIO}.csv"
                                                
OUTPUT_DIR = f"../movimiento/{ESCENARIO}/ventanas_npy_interpoladas" 
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"Leyendo datos de {INPUT_CSV}...")
df = pd.read_csv(INPUT_CSV)
rssi_valores = df['rssi'].values

total_muestras = len(rssi_valores)
print(f"Total de muestras leídas: {total_muestras}")

ventanas_creadas = 0
for inicio in range(0, total_muestras - MUESTRAS_POR_VENTANA_MAC + 1, SOLAPAMIENTO):
                                                               
    ventana_mac = rssi_valores[inicio : inicio + MUESTRAS_POR_VENTANA_MAC]                                     
    x_original = np.linspace(0, 1, num=MUESTRAS_POR_VENTANA_MAC)                                  
    x_nuevo = np.linspace(0, 1, num=TAMANO_OBJETIVO_GAN)                                      
    ventana_interpolada = np.interp(x_nuevo, x_original, ventana_mac)
                                               
    np_array = np.array(ventana_interpolada, dtype=np.float32)
    ruta_archivo = os.path.join(OUTPUT_DIR, f"ventana_{ventanas_creadas:04d}.npy")
    np.save(ruta_archivo, np_array)
    ventanas_creadas += 1

print(f"Se han generado {ventanas_creadas} ventanas interpoladas.")