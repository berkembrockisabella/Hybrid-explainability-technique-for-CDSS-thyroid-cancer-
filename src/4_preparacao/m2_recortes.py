# Etapa 6 do protocolo v7, partes 6.3 e 6.4: recorte de cada imagem a partir da bbox do
# MedSAM (script m1), no tamanho nativo, com a intensidade normalizada no proprio recorte.
#
# Pre-processamento minimo (protocolo, etapa 6): sem filtros, realce ou remocao de
# speckle. O recorte sai sempre da imagem original, sem anotacao desenhada.
#   recorte      quadrado centrado na bbox do MedSAM, MARGEM de cada lado, completado com
#                preto fora da imagem; gravado no tamanho nativo, sem redimensionar -- a
#                unica reamostragem acontece no treino, direto para a entrada de cada
#                backbone (6.5)
#   intensidade  percentis 1 e 99 do proprio recorte (MONAI), nunca da imagem inteira: no
#                ThyroidXL o brilho da imagem inteira se liga a malignidade
#
# Roda sem GPU. Retoma de onde parou (recorte ja gravado nao e refeito).
#
# Entrada: data/interim/4_preparacao/mascaras.csv. Saidas: data/interim/4_preparacao/
# recortes/<fonte>/<id_imagem>.png e imagens.csv (tabela de entrada do treino).

import os
import numpy as np
import pandas as pd
import torch
from PIL import Image
from monai.transforms import ScaleIntensityRangePercentiles

ENTRADA = "data/interim/4_preparacao/mascaras.csv"
PASTA = "data/interim/4_preparacao/recortes"
SAIDA = "data/interim/4_preparacao/imagens.csv"
MARGEM = 0.3

percentis = ScaleIntensityRangePercentiles(lower=1, upper=99, b_min=0.0, b_max=255.0, clip=True)
imagens = pd.read_csv(ENTRADA, low_memory=False)
linhas = []
for _, row in imagens.iterrows():
    caminho_recorte = os.path.join(PASTA, row["fonte"], row["id_imagem"] + ".png").replace("\\", "/")
    lado = int(round(max(row["bx1"] - row["bx0"], row["by1"] - row["by0"]) * (1 + 2 * MARGEM)))
    x0 = int(round((row["bx0"] + row["bx1"]) / 2 - lado / 2))
    y0 = int(round((row["by0"] + row["by1"]) / 2 - lado / 2))
    linha = row.to_dict()
    linha.update({"recorte": caminho_recorte, "lado_recorte_px": lado})
    linhas.append(linha)
    if os.path.exists(caminho_recorte):
        continue

    imagem = np.array(Image.open(row["imagem"]).convert("L"), dtype=np.float32)
    altura, largura = imagem.shape
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(largura, x0 + lado), min(altura, y0 + lado)
    # percentis so da parte dentro da imagem (o preto de fora nao conta)
    parte = percentis(torch.from_numpy(imagem[ya:yb, xa:xb])[None])[0].numpy()
    quadrado = np.zeros((lado, lado), dtype=np.float32)
    quadrado[ya - y0:yb - y0, xa - x0:xb - x0] = parte
    os.makedirs(os.path.dirname(caminho_recorte), exist_ok=True)
    Image.fromarray(quadrado.round().astype(np.uint8)).save(caminho_recorte)
    if len(linhas) % 2000 == 0:
        print(len(linhas), "de", len(imagens), "recortes")

resultado = pd.DataFrame(linhas)
resultado.to_csv(SAIDA, index=False)
print("Recortes feitos para", len(resultado), "imagens.")
print(resultado.groupby("fonte")["lado_recorte_px"].describe(percentiles=[0.1, 0.5, 0.9]).round(0))
print("Salvo em:", SAIDA)
