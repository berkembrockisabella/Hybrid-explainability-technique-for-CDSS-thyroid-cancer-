# Etapa 2 do pipeline, parte 2: representacao feita a mao para as caixas-brancas (decisao de 09/11/2026).
# Sobre os vetores do USFM ajustado, as caixas-brancas usavam a representacao aprendida pela rede -- por
# isso empataram com ela. Aqui elas recebem medidas radiomicas, que nao usam o rotulo de malignidade em
# nenhum momento: a unica diferenca entre os ramos passa a ser quem constroi a representacao.
#
#   imagem      o mesmo recorte de 224 x 224 que a rede recebe (m2_recortes.py) -- no tamanho nativo a area
#               em pixels entraria como medida, e o tamanho do recorte se liga a classe em sentidos opostos
#               nas duas bases (atalho que a rede nao recebe)
#   mascara     a do MedSAM no mesmo recorte (m2_recortes.py)
#   medidas     PyRadiomics, so a imagem original (sem wavelet nem LoG -- navalha de Occam), classes padrao 2D:
#               firstorder, shape2D, glcm, glrlm, glszm, gldm, ngtdm
#   faixas      binWidth = 5 -- a documentacao pede de 30 a 130 faixas; numa amostra de 300 recortes a faixa de
#               intensidade dentro do nodulo foi de 94 a 255 (mediana 241 no ThyroidXL e 214 no TN5000), o que
#               da de 19 a 51 faixas, quase sempre acima de 30
#   unidade     uma linha por imagem; a previsao do nodulo junta as imagens no s6, como na rede
#   falha       medida que nao sai fica com 0.0 e a imagem e marcada em `falhou` (nao e descartada)
#
# PyRadiomics: o pacote 3.1.0 do PyPI nao instala (metadados quebrados); instalar pelo GitHub:
#   pip install git+https://github.com/AIM-Harvard/pyradiomics
# Roda sem GPU. Retoma de onde parou (grava a cada SALVAR_A_CADA imagens). Antes: m2_recortes.py.
# Saida: data/processed/2_modelo/radiomica.csv.

import os
import logging
import numpy as np
import pandas as pd
import SimpleITK as sitk
import radiomics
from radiomics import featureextractor
from PIL import Image

IMAGENS = "data/interim/4_preparacao/imagens.csv"
SAIDA = "data/processed/2_modelo/radiomica.csv"
LARGURA_FAIXA = 5
CLASSES = ["firstorder", "shape2D", "glcm", "glrlm", "glszm", "gldm", "ngtdm"]
SALVAR_A_CADA = 500

# a PyRadiomics avisa a cada imagem que a mascara foi corrigida etc.; so erros interessam
radiomics.setVerbosity(logging.ERROR)
extrator = featureextractor.RadiomicsFeatureExtractor(binWidth=LARGURA_FAIXA, force2D=True, label=1)
extrator.disableAllFeatures()
for classe in CLASSES:
    extrator.enableFeatureClassByName(classe)
extrator.disableAllImageTypes()
extrator.enableImageTypeByName("Original")

imagens = pd.read_csv(IMAGENS, low_memory=False)
imagens = imagens.reset_index(drop=True)
linhas = []
feitas = set()
if os.path.exists(SAIDA):
    anteriores = pd.read_csv(SAIDA)
    linhas = anteriores.to_dict("records")
    feitas = set(anteriores["id_imagem"])
    print("Retomando:", len(feitas), "imagens ja extraidas")
colunas_medidas = None

for _, row in imagens.iterrows():
    if row["id_imagem"] in feitas:
        continue
    recorte = Image.open(row["recorte"]).convert("L")
    mascara = np.array(Image.open(row["mascara_recorte"]).convert("L")) > 0
    imagem_itk = sitk.GetImageFromArray(np.array(recorte, dtype=np.float32))
    mascara_itk = sitk.GetImageFromArray(mascara.astype(np.uint8))

    linha = {"fonte": row["fonte"], "id_imagem": row["id_imagem"], "id_nodulo": row["id_nodulo"], "mal": int(row["mal"]), "falhou": 0}
    try:
        resultado = extrator.execute(imagem_itk, mascara_itk)
        medidas = {chave: float(valor) for chave, valor in resultado.items() if chave.startswith("original_")}
        if colunas_medidas is None:
            colunas_medidas = list(medidas)
    except Exception as erro:
        print("Falhou:", row["id_imagem"], "--", erro)
        medidas = {}
        linha["falhou"] = 1
    linha.update(medidas)
    linhas.append(linha)

    if len(linhas) % SALVAR_A_CADA == 0:
        # grava num temporario e troca de uma vez -- uma interrupcao no meio da gravacao deixaria o CSV cortado,
        # e a retomada seguinte leria so a parte que sobrou
        pd.DataFrame(linhas).to_csv(SAIDA + ".tmp", index=False)
        os.replace(SAIDA + ".tmp", SAIDA)
        print(len(linhas), "de", len(imagens), "imagens")

resultado = pd.DataFrame(linhas)
# imagem que falhou antes da primeira coluna existir fica com 0.0, como as medidas que nao sairam
resultado = resultado.fillna(0.0)
os.makedirs(os.path.dirname(SAIDA), exist_ok=True)
resultado.to_csv(SAIDA + ".tmp", index=False)
os.replace(SAIDA + ".tmp", SAIDA)

medidas = [c for c in resultado.columns if c.startswith("original_")]
print("Medidas radiomicas calculadas para", len(resultado), "imagens de", resultado["id_nodulo"].nunique(), "nodulos.")
print("Medidas por imagem:", len(medidas))
print(pd.Series([c.split("_")[1] for c in medidas]).value_counts())
print("Falhas:")
print(resultado.groupby("fonte")["falhou"].sum())
print(resultado[["original_shape2D_PixelSurface", "original_firstorder_Range"]].describe().round(1))
print("Salvo em:", SAIDA)
