# Etapa 11 do protocolo v7: monta a base final, uma linha por nodulo do ThyroidXL e do
# TN5000, com as cinco caracteristicas ACR, o contexto e a malignidade.
#
# Fonte de cada caracteristica (etapa 9.6, revisada em 11/10/2026: um unico extrator para
# tudo, pela navalha de Occam, com duas excecoes declaradas):
#   composicao, ecogenicidade, margem, macro, puntiforme   extrator escolhido (MobileNetV2
#                     com BatchNorm fixa), media dos 5 modelos das dobras e das 3 sementes,
#                     media das imagens do nodulo
#   forma             regra geometrica sem treino: razao altura/largura media da mascara do
#                     MedSAM > 1 -> mais alta que larga (3 pontos) -- mais simples que o
#                     extrator e mais precisa na cv (0,93 contra 0,83)
#   periferico        InceptionV3 congelada + LogisticRegression(class_weight="balanced"),
#                     ajustada no treino inteiro da STN -- pelo extrator, o periferico sai em
#                     28% do TN5000 e 2% do ThyroidXL e passa a identificar a fonte (10.4 sobe
#                     de 0,64 para 0,71); a InceptionV3 quase nunca preve sim, o que e neutro
# Confianca: probabilidade da classe prevista (focos: probabilidade de sim). Forma: a razao
# altura/largura no lugar da confianca. Nada e imputado.
#
# Antes: rodada do MobileNetV2 com PREVER_BASE_FINAL = True e o b1_linhas_de_base.py (os
# vetores da InceptionV3 no treino da STN). Rodar no Windows (GPU opcional: inferencia da
# InceptionV3 nas imagens fora do treino, guardada em cache).
# Saida: data/processed/base_final.csv.

import os
import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PREVISOES = "data/processed/5_extratores/mobilenetv2_100_peso_lr0.0001_bnfixa/previsoes.csv"
IMAGENS = "data/interim/4_preparacao/imagens.csv"
VETORES_TREINO = "data/processed/5_extratores/vetores/inception_v3.tv_in1k.npz"
VETORES_FORA = "data/processed/5_extratores/vetores/inception_v3.tv_in1k_fora_do_treino.npz"
SAIDA = "data/processed/base_final.csv"
BACKBONE_PERIFERICO = "inception_v3.tv_in1k"
CABECAS = {"composition": 3, "echogenicity": 4, "margin": 3}
MAPA_PONTOS = {"margin": {0: 0, 1: 2, 2: 3}}
FOCOS_EXTRATOR = ["foci_macro", "foci_punctate"]
CONTEXTO = ["size_mm", "location", "age", "sex"]
LOTE = 32

dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
imagens = pd.read_csv(IMAGENS, low_memory=False)
nodulos = imagens.groupby("id_nodulo").agg(fonte=("fonte", "first"), grupo=("grupo", "first"), divisao=("divisao", "first"), split_original=("split_original", "first"), tinha_caliper=("tinha_caliper", "max"), shape_razao=("razao_altura_largura", "mean"), mal=("mal", "first"), **{c: (c, "first") for c in CONTEXTO + ["foci_rim"]})

# ---------- MobileNetV2: composicao, ecogenicidade, margem, macro, puntiforme ----------
previsoes = pd.read_csv(PREVISOES, low_memory=False)
previsoes = previsoes[(previsoes["origem"] == "media_dobras") & (previsoes["divisao"] == "base_final")]
assert len(previsoes) > 0, "previsoes sem a base final: rodar o t1 com PREVER_BASE_FINAL = True"
por_nodulo = previsoes.groupby(["id_nodulo", "semente"]).mean(numeric_only=True).groupby("id_nodulo").mean()
extrator = pd.DataFrame(index=por_nodulo.index)
for nome, n_classes in CABECAS.items():
    probabilidades = por_nodulo[["p_" + nome + "_" + str(c) for c in range(n_classes)]].values
    indice = probabilidades.argmax(axis=1)
    extrator[nome] = pd.Series(indice, index=por_nodulo.index).map(MAPA_PONTOS[nome]) if nome in MAPA_PONTOS else indice
    extrator[nome + "_conf"] = probabilidades.max(axis=1)
for nome in FOCOS_EXTRATOR:
    extrator[nome] = (por_nodulo["p_" + nome] > 0.5).astype(int)
    extrator[nome + "_conf"] = por_nodulo["p_" + nome]

# ---------- forma pela regra geometrica ----------
nodulos["shape"] = np.where(nodulos["shape_razao"] > 1, 3, 0)
nodulos.loc[nodulos["shape_razao"].isna(), "shape"] = np.nan

# ---------- periferico: InceptionV3 congelada + regressao logistica ----------
fora = imagens[imagens["divisao"] != "treino"].reset_index(drop=True)
if os.path.exists(VETORES_FORA):
    salvo = np.load(VETORES_FORA, allow_pickle=True)
    vetores_fora = pd.DataFrame(salvo["vetores"], index=salvo["id_nodulo"])
    print("Vetores da InceptionV3 fora do treino: ja calculados")
else:
    rede = timm.create_model(BACKBONE_PERIFERICO, pretrained=True, num_classes=0).to(dispositivo).eval()
    configuracao = timm.data.resolve_data_config(model=rede)
    configuracao["crop_pct"] = 1.0
    transformacao = timm.data.create_transform(**configuracao)
    partes = []
    for inicio in range(0, len(fora), LOTE):
        lote = torch.stack([transformacao(Image.open(caminho).convert("RGB")) for caminho in fora["recorte"].values[inicio:inicio + LOTE]]).to(dispositivo)
        with torch.no_grad():
            partes.append(rede(lote).float().cpu().numpy())
        if (inicio // LOTE) % 100 == 0:
            print("InceptionV3:", inicio + len(lote), "de", len(fora), "imagens")
    por_imagem = pd.DataFrame(np.concatenate(partes))
    por_imagem["id_nodulo"] = fora["id_nodulo"].values
    vetores_fora = por_imagem.groupby("id_nodulo").mean()
    np.savez_compressed(VETORES_FORA, vetores=vetores_fora.values, id_nodulo=vetores_fora.index.values)

salvo = np.load(VETORES_TREINO, allow_pickle=True)
vetores_treino = pd.DataFrame(salvo["vetores"], index=salvo["id_nodulo"])
rotulo_treino = nodulos.loc[vetores_treino.index, "foci_rim"]
com_rotulo = rotulo_treino.notna().values
classificador = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
classificador.fit(vetores_treino.values[com_rotulo], rotulo_treino.values[com_rotulo].astype(int))
periferico = pd.DataFrame({"foci_rim": classificador.predict(vetores_fora.values), "foci_rim_conf": classificador.predict_proba(vetores_fora.values)[:, 1]}, index=vetores_fora.index)
# so relatado: periferico nos testes (a escolha foi feita na validacao cruzada, etapa 7)
for divisao in ["teste_interno", "teste_externo"]:
    ids = nodulos.index[(nodulos["divisao"] == divisao) & nodulos["foci_rim"].notna()]
    print("Periferico (InceptionV3 congelada),", divisao, ": F1 macro", round(f1_score(nodulos.loc[ids, "foci_rim"].astype(int), periferico.loc[ids, "foci_rim"], average="macro", zero_division=0), 3), "em", len(ids), "nodulos")

# ---------- base final: uma linha por nodulo do ThyroidXL e do TN5000 ----------
base = nodulos[nodulos["divisao"] == "base_final"].drop(columns=["divisao", "foci_rim"])
base["split_oficial"] = np.where(base["fonte"] == "thyroidxl", base["split_original"], np.nan)
base = base.drop(columns=["split_original"]).join(extrator).join(periferico)
base.index.name = "id_nodulo"
base = base.reset_index()[["fonte", "id_nodulo", "grupo", "split_oficial", "tinha_caliper",
    "composition", "composition_conf", "echogenicity", "echogenicity_conf", "shape", "shape_razao", "margin", "margin_conf",
    "foci_macro", "foci_macro_conf", "foci_rim", "foci_rim_conf", "foci_punctate", "foci_punctate_conf"] + CONTEXTO + ["mal"]]

# ---------- conferencias ----------
problemas = []
if base["id_nodulo"].duplicated().any():
    problemas.append("id_nodulo repetido")
acr = ["composition", "echogenicity", "shape", "margin", "foci_macro", "foci_rim", "foci_punctate"]
if base[acr].isna().any().any():
    problemas.append("caracteristica ACR ausente: " + str(base[acr].isna().sum()[base[acr].isna().sum() > 0].to_dict()))
print("Conferencias:", "nenhum problema" if not problemas else problemas)

base.to_csv(SAIDA, index=False)
print(base.groupby("fonte").agg(nodulos=("id_nodulo", "size"), malignos=("mal", "mean")).round(3))
for coluna in acr:
    print(coluna, base.groupby("fonte")[coluna].value_counts(normalize=True).round(3).unstack(fill_value=0).to_dict("index"))
print("Ausentes por coluna:", base.isna().sum()[base.isna().sum() > 0].to_dict())
print("Base final montada para", len(base), "nodulos.")
print("Salvo em:", SAIDA)
