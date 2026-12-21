# Etapa 1 (pre-processamento): recorte de cada imagem a partir da bbox do MedSAM (m1), com a
# intensidade normalizada no proprio recorte e o tamanho que o USFM recebe (224 x 224).
#
#   recorte      quadrado centrado na bbox do MedSAM, MARGEM de cada lado, completado com preto
#                fora da imagem. Sem filtros, realce ou remocao de speckle
#   intensidade  percentis 1 e 99 do proprio recorte (MONAI), nunca da imagem inteira: no
#                ThyroidXL o brilho da imagem inteira se liga a malignidade
#   tamanho      TAMANHO x TAMANHO: imagem por interpolacao bicubica (a mesma do USFM no timm),
#                mascara do MedSAM pelo vizinho mais proximo (continua binaria)
#
# Roda sem GPU. Retoma de onde parou: recorte ja gravado nao e refeito.
#
# Entrada: data/interim/4_preparacao/mascaras.csv (m1). Saidas em data/interim/4_preparacao/:
# recortes224/<fonte>/<id_imagem>.png, mascaras224/<fonte>/<id_imagem>.png e imagens.csv
# (tabela de entrada das etapas seguintes).

import os
import numpy as np
import pandas as pd
import torch
from PIL import Image
from monai.transforms import ScaleIntensityRangePercentiles

ENTRADA = "data/interim/4_preparacao/mascaras.csv"
PASTA_RECORTES = "data/interim/4_preparacao/recortes224"
PASTA_MASCARAS = "data/interim/4_preparacao/mascaras224"
SAIDA = "data/interim/4_preparacao/imagens.csv"
COLUNAS = ["fonte", "id_imagem", "id_nodulo", "grupo", "mal", "tirads_informado", "recorte", "mascara_recorte"]
MARGEM = 0.3
TAMANHO = 224

percentis = ScaleIntensityRangePercentiles(lower=1, upper=99, b_min=0.0, b_max=255.0, clip=True)

imagens = pd.read_csv(ENTRADA, low_memory=False)
linhas = []
for _, row in imagens.iterrows():
    caminho_recorte = os.path.join(PASTA_RECORTES, row["fonte"], row["id_imagem"] + ".png").replace("\\", "/")
    caminho_mascara = os.path.join(PASTA_MASCARAS, row["fonte"], row["id_imagem"] + ".png").replace("\\", "/")
    if not (os.path.exists(caminho_recorte) and os.path.exists(caminho_mascara)):
        lado = int(round(max(row["bx1"] - row["bx0"], row["by1"] - row["by0"]) * (1 + 2 * MARGEM)))
        x0 = int(round((row["bx0"] + row["bx1"]) / 2 - lado / 2))
        y0 = int(round((row["by0"] + row["by1"]) / 2 - lado / 2))
        imagem = np.array(Image.open(row["imagem"]).convert("L"), dtype=np.float32)
        mascara = np.array(Image.open(row["mascara_medsam"]).convert("L")) > 127
        altura, largura = imagem.shape
        xa, ya, xb, yb = max(0, x0), max(0, y0), min(largura, x0 + lado), min(altura, y0 + lado)
        # percentis so da parte dentro da imagem (o preto de fora nao conta)
        parte = percentis(torch.from_numpy(imagem[ya:yb, xa:xb])[None])[0].numpy()
        quadrado = np.zeros((lado, lado), dtype=np.float32)
        quadrado[ya - y0:yb - y0, xa - x0:xb - x0] = parte
        quadrado_mascara = np.zeros((lado, lado), dtype=np.uint8)
        quadrado_mascara[ya - y0:yb - y0, xa - x0:xb - x0] = mascara[ya:yb, xa:xb] * 255
        os.makedirs(os.path.dirname(caminho_recorte), exist_ok=True)
        os.makedirs(os.path.dirname(caminho_mascara), exist_ok=True)
        Image.fromarray(np.round(quadrado).astype(np.uint8)).resize((TAMANHO, TAMANHO), Image.BICUBIC).save(caminho_recorte)
        Image.fromarray(quadrado_mascara).resize((TAMANHO, TAMANHO), Image.NEAREST).save(caminho_mascara)
    linha = row.to_dict()
    linha["recorte"] = caminho_recorte
    linha["mascara_recorte"] = caminho_mascara
    linhas.append(linha)
    if len(linhas) % 2000 == 0:
        print(len(linhas), "de", len(imagens), "recortes")

resultado = pd.DataFrame(linhas)[COLUNAS]
resultado.to_csv(SAIDA, index=False)
print("Recortes de", TAMANHO, "x", TAMANHO, "para", len(resultado), "imagens:")
print(resultado.groupby("fonte").agg(imagens=("id_imagem", "size"), nodulos=("id_nodulo", "nunique"), malignos_imagens=("mal", "mean")).round(3))
print("Salvo em:", SAIDA)
