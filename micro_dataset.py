import os
import numpy as np
from PIL import Image

# Configuração das dimensões desejadas
resolutions = {
    "512": (512, 512),
    "1024": (1024, 1024),
    "2048": (2048, 2048),
    "4K": (3840, 2160)
}

os.makedirs("micro_dataset/clean", exist_ok=True)

for name, res in resolutions.items():
    # Cria uma matriz de ruído aleatório RGB para estressar o SRM/FFT uniformemente
    img_array = np.random.randint(0, 255, (res[1], res[0], 3), dtype=np.uint8)
    img = Image.fromarray(img_array)
    
    # Salva em PNG (Sem perdas, pesado para memória)
    img.save(f"micro_dataset/clean/test_{name}.png", "PNG")
    
    # Salva em JPEG (Comprimido em blocos 8x8, ativa o DCT)
    img.save(f"micro_dataset/clean/test_{name}.jpg", "JPEG", quality=90)

print("Imagens de estrutura base geradas com sucesso!")