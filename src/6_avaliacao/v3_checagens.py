# Etapa 10 do protocolo v7, partes 10.2 a 10.5: checagens indiretas da base final, que nao
# tem rotulo de caracteristica. Nenhuma aprova ou reprova sozinha: os numeros sao
# relatados e um sinal ruim e investigado caso a caso. (10.1, o Grad-CAM, fica no
# v4_gradcam.py.)
#
#   10.2 sentido clinico   AUC de cada caracteristica prevista (em pontos ACR) para
#                          malignidade, por base -- direcao invertida, ou separacao muito
#                          maior numa base que na outra, e sinal de problema
#   10.3 nivel TR          TR calculado pela soma dos pontos previstos contra o informado
#                          no ThyroidXL: F1 macro, iguais, ate 1 nivel de diferenca
#   10.4 vazamento da fonte  LogisticRegression prevendo a fonte (ThyroidXL ou TN5000) so
#                          pelas caracteristicas previstas, validacao cruzada por grupo
#   10.5 caliper           no TN5000, a mesma regressao prevendo tinha_caliper pelas
#                          caracteristicas previstas, dentro de cada classe de malignidade
# Tambem: distribuicao das classes previstas por base, lado a lado com a STN (11.5).
#
# Roda sem GPU. Saidas em data/processed/6_avaliacao/: checagens.csv (uma linha por
# medida) e distribuicao_base_final.csv.

import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = "data/processed/base_final.csv"
IMAGENS = "data/interim/4_preparacao/imagens.csv"
SAIDA = "data/processed/6_avaliacao"
ACR = ["composition", "echogenicity", "shape", "margin", "foci_macro", "foci_rim", "foci_punctate"]
PONTOS_FOCOS = {"foci_macro": 1, "foci_rim": 2, "foci_punctate": 3}

base = pd.read_csv(BASE, low_memory=False)
imagens = pd.read_csv(IMAGENS, low_memory=False).drop_duplicates("id_nodulo").set_index("id_nodulo")
base["tirads_informado"] = base["id_nodulo"].map(imagens["tirads_informado"])
linhas = []

# ---------- 10.2 AUC de cada caracteristica para malignidade ----------
for fonte, parte in base.groupby("fonte"):
    for coluna in ACR:
        linhas.append({"checagem": "10.2 AUC para malignidade", "fonte": fonte, "medida": coluna, "valor": roc_auc_score(parte["mal"], parte[coluna])})

# ---------- 10.3 nivel TR calculado contra o informado ----------
pontos = base["composition"] + base["echogenicity"] + base["shape"] + base["margin"]
for coluna, valor in PONTOS_FOCOS.items():
    pontos = pontos + valor * base[coluna]
base["pontos"] = pontos
base["tr_calculado"] = np.select([pontos <= 1, pontos == 2, pontos == 3, pontos <= 6], [1, 2, 3, 4], 5)
for fonte, parte in base.groupby("fonte"):
    linhas.append({"checagem": "10.3 nivel TR", "fonte": fonte, "medida": "AUC da soma dos pontos", "valor": roc_auc_score(parte["mal"], parte["pontos"])})
xl = base[(base["fonte"] == "thyroidxl") & base["tirads_informado"].notna()]
linhas.append({"checagem": "10.3 nivel TR", "fonte": "thyroidxl", "medida": "AUC do TR informado (referencia)", "valor": roc_auc_score(xl["mal"], xl["tirads_informado"])})
linhas.append({"checagem": "10.3 nivel TR", "fonte": "thyroidxl", "medida": "F1 macro, calculado x informado", "valor": f1_score(xl["tirads_informado"].astype(int), xl["tr_calculado"], average="macro")})
linhas.append({"checagem": "10.3 nivel TR", "fonte": "thyroidxl", "medida": "fracao igual", "valor": (xl["tr_calculado"] == xl["tirads_informado"]).mean()})
linhas.append({"checagem": "10.3 nivel TR", "fonte": "thyroidxl", "medida": "fracao ate 1 nivel", "valor": ((xl["tr_calculado"] - xl["tirads_informado"]).abs() <= 1).mean()})
linhas.append({"checagem": "10.3 nivel TR", "fonte": "thyroidxl", "medida": "diferenca media (calculado - informado)", "valor": (xl["tr_calculado"] - xl["tirads_informado"]).mean()})

# ---------- 10.4 a fonte vaza pelas caracteristicas? ----------
classificador = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
divisor = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
alvo = (base["fonte"] == "tn5000").astype(int)
auc = cross_val_score(classificador, base[ACR].values, alvo, groups=base["grupo"], cv=divisor, scoring="roc_auc")
linhas.append({"checagem": "10.4 fonte pelas caracteristicas", "fonte": "ambas", "medida": "AUC (cv por grupo)", "valor": auc.mean()})
# referencia: a malignidade sozinha ja prevendo a fonte (as bases tem proporcoes opostas)
linhas.append({"checagem": "10.4 fonte pelas caracteristicas", "fonte": "ambas", "medida": "AUC da malignidade sozinha (referencia)", "valor": roc_auc_score(alvo, base["mal"])})
for mal, parte in base.groupby("mal"):
    alvo_parte = (parte["fonte"] == "tn5000").astype(int)
    auc = cross_val_score(classificador, parte[ACR].values, alvo_parte, groups=parte["grupo"], cv=divisor, scoring="roc_auc")
    linhas.append({"checagem": "10.4 fonte pelas caracteristicas", "fonte": "ambas", "medida": "AUC dentro de mal=" + str(int(mal)), "valor": auc.mean()})

# ---------- 10.5 o caliper vira atalho? ----------
tn = base[base["fonte"] == "tn5000"]
for mal, parte in tn.groupby("mal"):
    auc = cross_val_score(classificador, parte[ACR].values, parte["tinha_caliper"].astype(int), groups=parte["grupo"], cv=divisor, scoring="roc_auc")
    linhas.append({"checagem": "10.5 caliper pelas caracteristicas", "fonte": "tn5000", "medida": "AUC dentro de mal=" + str(int(mal)), "valor": auc.mean()})
    for coluna in ACR:
        linhas.append({"checagem": "10.5 caliper pelas caracteristicas", "fonte": "tn5000", "medida": coluna + ", mal=" + str(int(mal)) + ": fracao com caliper - sem", "valor": parte.loc[parte["tinha_caliper"] == 1, coluna].astype(bool).mean() - parte.loc[parte["tinha_caliper"] == 0, coluna].astype(bool).mean()})

resultado = pd.DataFrame(linhas)
resultado.to_csv(os.path.join(SAIDA, "checagens.csv"), index=False)

# ---------- distribuicao das classes previstas, ao lado da STN ----------
stn = imagens[imagens["fonte"] == "stn"]
linhas = []
for coluna in ACR:
    for fonte, valores in [("stn (rotulo)", stn[coluna]), ("thyroidxl", base.loc[base["fonte"] == "thyroidxl", coluna]), ("tn5000", base.loc[base["fonte"] == "tn5000", coluna])]:
        for classe, fracao in valores.dropna().value_counts(normalize=True).sort_index().items():
            linhas.append({"caracteristica": coluna, "classe": int(classe), "fonte": fonte, "fracao": fracao})
distribuicao = pd.DataFrame(linhas)
caminho = os.path.join(SAIDA, "distribuicao_base_final.csv").replace("\\", "/")
distribuicao.to_csv(caminho, index=False)

pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 200)
print(resultado.pivot_table(index=["checagem", "medida"], columns="fonte", values="valor", aggfunc="first").round(3))
print(distribuicao.pivot_table(index=["caracteristica", "classe"], columns="fonte", values="fracao", aggfunc="first").fillna(0).round(3))
print("Checagens feitas para", len(base), "nodulos.")
print("Salvo em:", SAIDA)
