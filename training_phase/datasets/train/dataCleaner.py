def cleaner(path):
    with open(path, "r") as f:
        txt = f.read()

    for line in txt.splitlines():
        if line.startswith("CSI_DATA") or line.startswith("type,id,mac"):
            print(line)


cleaner("./csi/csi_data12.txt") 
            