import os
import time
import csv
import objc

                                  
objc.loadBundle('CoreWLAN', bundle_path='/System/Library/Frameworks/CoreWLAN.framework', module_globals=globals())

ESCENARIO = "-"                                    
DURACION_SEGUNDOS = 60                                       
TASA_MUESTREO = 0.05                                                

OUTPUT_DIR = f"rssi/habitacion_test_final/{ESCENARIO}"
os.makedirs(OUTPUT_DIR, exist_ok=True)
csv_path = os.path.join(OUTPUT_DIR, f"{ESCENARIO}_bruto.csv")

def get_mac_rssi():
    try:
        iface = CWInterface.interface()
        return iface.rssiValue() if iface else -100
    except: return -100

print(f"Preparando captura para: {ESCENARIO}")
print("Comenzando en 3, 2, 1...")
time.sleep(3)

with open(csv_path, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(["Timestamp", "RSSI"])
    
    inicio = time.time()
    muestras = 0
    print(f"Grabando durante {DURACION_SEGUNDOS} segundos...")
    
    while time.time() - inicio < DURACION_SEGUNDOS:
        rssi = get_mac_rssi()
        timestamp = time.time() - inicio
        writer.writerow([f"{timestamp:.3f}", rssi])
        muestras += 1
        time.sleep(TASA_MUESTREO)

print(f"Se guardaron {muestras} muestras en '{csv_path}'.")