# Etapa 2 do pipeline: junta as quatro bases pre-processadas numa tabela unica, com as
# mesmas colunas e o mesmo vocabulario (pontos do ACR TI-RADS), e confere a padronizacao.
#
# A DDTI fica de fora (protocolo v7, etapa 3.5): rotulos de laudo em lexico antigo, sem
# como conferir com o nivel TR, e so 110 casos com um contorno e laudo completo.
#
# Papel de cada base (protocolo v7, etapa 1):
#   stn               treino e teste interno do extrator
#   stanford          teste externo do extrator
#   thyroidxl, tn5000 base final (tem malignidade; os descritores serao previstos)
#
# Saida: data/interim/2_preprocessamento/imagens.csv (uma linha por imagem).

import os
import numpy as np
import pandas as pd
from PIL import Image

PASTA = "data/interim/2_preprocessamento"
BASES = ["thyroidxl", "tn5000", "stn", "stanford"]
PAPEL = {"stn": "extrator", "stanford": "extrator", "thyroidxl": "base_final", "tn5000": "base_final"}
COLUNAS = [
    "fonte", "papel", "id_imagem", "id_nodulo", "grupo", "imagem", "mascara_referencia",
    "xmin", "ymin", "xmax", "ymax", "split_original",
    "composition", "echogenicity", "shape", "margin", "echogenic_foci", "foci_macro", "foci_rim", "foci_punctate", "focos_soma3",
    "tirads_informado", "mal", "confirmacao", "age", "sex", "location", "size_mm",
    "vista", "doppler", "pixels_marcador_removidos", "tinha_caliper",
]
# vocabulario do ACR (protocolo, secao 3): valores permitidos em cada coluna
VALORES_ACR = {"composition": {0, 1, 2}, "echogenicity": {0, 1, 2, 3}, "shape": {0, 3}, "margin": {0, 2, 3}, "echogenic_foci": {0, 1, 2, 3, 4, 5, 6}}

tabelas = []
for base in BASES:
    tabela = pd.read_csv(os.path.join(PASTA, base + ".csv"))
    tabela["papel"] = PAPEL[base]
    for coluna in COLUNAS:
        if coluna not in tabela.columns:
            tabela[coluna] = np.nan
    tabelas.append(tabela[COLUNAS])
juntas = pd.concat(tabelas, ignore_index=True)
# TN5000: imagem que tinha caliper antes do inpainting -- para checar na etapa 10 se o
# residuo vira atalho (protocolo v7, etapa 4.3); nas outras bases fica ausente
juntas["tinha_caliper"] = np.where(juntas["fonte"] == "tn5000", (juntas["pixels_marcador_removidos"] > 0).astype(float), np.nan)

# ---------- conferencias da padronizacao ----------
problemas = []
if juntas["id_imagem"].duplicated().any():
    problemas.append("id_imagem repetido: " + str(int(juntas["id_imagem"].duplicated().sum())))
for coluna, permitidos in VALORES_ACR.items():
    fora = juntas[coluna].notna() & ~juntas[coluna].isin(permitidos)
    if fora.any():
        problemas.append(coluna + " fora do vocabulario ACR: " + str(int(fora.sum())))
sem_bbox = juntas["xmin"].isna()
if sem_bbox.any():
    problemas.append("imagens sem bbox: " + str(int(sem_bbox.sum())) + " " + str(juntas.loc[sem_bbox, "fonte"].value_counts().to_dict()))
# todas as imagens em tons de cinza (um canal): confere uma amostra de cada base
for base, parte in juntas.groupby("fonte"):
    for caminho in parte["imagem"].sample(min(20, len(parte)), random_state=42):
        if Image.open(caminho).mode != "L":
            problemas.append(base + ": imagem que nao esta em cinza: " + caminho)
            break
# grupo de paciente nunca mistura fontes
if (juntas.groupby("grupo")["fonte"].nunique() > 1).any():
    problemas.append("grupo de paciente com mais de uma fonte")

juntas.to_csv(os.path.join(PASTA, "imagens.csv"), index=False)
pd.set_option("display.width", 200)
print(juntas.groupby("fonte").agg(imagens=("id_imagem", "size"), nodulos=("id_nodulo", "nunique"), grupos=("grupo", "nunique"), com_mascara=("mascara_referencia", lambda s: int(s.notna().sum())), malignos=("mal", "sum")))
print("Conferencias:", "nenhum problema" if len(problemas) == 0 else "")
for problema in problemas:
    print("  -", problema)
print("Imagens na tabela unica:", len(juntas))
print("Salvo em:", os.path.join(PASTA, "imagens.csv"))
