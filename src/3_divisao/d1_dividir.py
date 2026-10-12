# Etapa 5 do protocolo v7: divisao das bases do extrator, feita uma vez, antes de qualquer
# ajuste, e gravada para todas as etapas seguintes lerem.
#
#   stn        treino (N_DOBRAS dobras) e teste interno (FRACAO_TESTE dos pacientes)
#   stanford   teste externo, inteiro, sem divisao
#   thyroidxl, tn5000   base final: nao sao divididas aqui (so recebem a inferencia); o
#                       split oficial do ThyroidXL fica na coluna split_original
#
# Por grupo de paciente: o mesmo paciente nunca fica em dois conjuntos nem em duas dobras.
# Estratificada pela classe mais rara do nodulo: para cada nodulo, entre as suas classes
# ACR (composicao, ecogenicidade, forma, margem e cada tipo de foco), fica a de menor
# frequencia na STN -- assim o teste e cada dobra recebem os casos raros na mesma proporcao.
# O teste interno e uma das N_DOBRAS de um StratifiedGroupKFold (estratificado e por grupo,
# o que o GroupShuffleSplit nao faz), e as dobras saem de outro StratifiedGroupKFold no
# resto. A parada antecipada (10% dos pacientes do treino de cada dobra) e sorteada no
# treino, nao aqui.
#
# Saidas em data/interim/3_divisao/: imagens.csv (tabela da etapa 4 com "divisao" e
# "dobra"; dobra so no treino) e proporcoes.csv (estratos por conjunto e por dobra).

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ENTRADA = "data/interim/2_preprocessamento/imagens.csv"
SAIDA = "data/interim/3_divisao"
N_DOBRAS = 5
FRACAO_TESTE = 0.2
SEMENTE = 42
CARACTERISTICAS = ["composition", "echogenicity", "shape", "margin", "foci_macro", "foci_rim", "foci_punctate"]

os.makedirs(SAIDA, exist_ok=True)
imagens = pd.read_csv(ENTRADA, low_memory=False)
imagens["divisao"] = imagens["fonte"].map({"stanford": "teste_externo", "thyroidxl": "base_final", "tn5000": "base_final"})
imagens["dobra"] = np.nan

# ---------- estrato de cada nodulo da STN: a sua classe mais rara ----------
nodulos = imagens[imagens["fonte"] == "stn"].drop_duplicates("id_nodulo").reset_index(drop=True)
frequencias = {coluna: nodulos[coluna].value_counts(normalize=True) for coluna in CARACTERISTICAS}
estratos = []
for _, row in nodulos.iterrows():
    mais_rara, menor = "", 1.0
    for coluna in CARACTERISTICAS:
        if pd.notna(row[coluna]) and frequencias[coluna][row[coluna]] < menor:
            mais_rara, menor = coluna + "=" + str(int(row[coluna])), frequencias[coluna][row[coluna]]
    estratos.append(mais_rara)
nodulos["estrato"] = estratos

# ---------- teste interno: uma dobra de 1/FRACAO_TESTE ----------
divisor = StratifiedGroupKFold(n_splits=int(round(1 / FRACAO_TESTE)), shuffle=True, random_state=SEMENTE)
_, indices_teste = next(divisor.split(nodulos, nodulos["estrato"], nodulos["grupo"]))
nodulos["divisao"] = "treino"
nodulos.loc[indices_teste, "divisao"] = "teste_interno"

# ---------- dobras no treino ----------
treino = nodulos[nodulos["divisao"] == "treino"]
divisor = StratifiedGroupKFold(n_splits=N_DOBRAS, shuffle=True, random_state=SEMENTE)
for dobra, (_, indices) in enumerate(divisor.split(treino, treino["estrato"], treino["grupo"])):
    nodulos.loc[treino.index[indices], "dobra"] = dobra

# leva a divisao do nodulo para as suas imagens
mapa = nodulos.set_index("id_nodulo")
stn = imagens["fonte"] == "stn"
imagens.loc[stn, "divisao"] = imagens.loc[stn, "id_nodulo"].map(mapa["divisao"])
imagens.loc[stn, "dobra"] = imagens.loc[stn, "id_nodulo"].map(mapa["dobra"])
imagens["estrato"] = imagens["id_nodulo"].map(mapa["estrato"])

# ---------- conferencias ----------
problemas = []
if (imagens.groupby("grupo")["divisao"].nunique() > 1).any():
    problemas.append("grupo de paciente em mais de um conjunto")
if (imagens[imagens["divisao"] == "treino"].groupby("grupo")["dobra"].nunique() > 1).any():
    problemas.append("grupo de paciente em mais de uma dobra")
if imagens["divisao"].isna().any():
    problemas.append("imagens sem divisao: " + str(int(imagens["divisao"].isna().sum())))
print("Conferencias:", "nenhum problema" if not problemas else problemas)

linhas = []
for _, row in nodulos.iterrows():
    conjunto = row["divisao"] if row["divisao"] == "teste_interno" else "dobra_" + str(int(row["dobra"]))
    linhas.append({"conjunto": conjunto, "estrato": row["estrato"]})
proporcoes = pd.crosstab(pd.DataFrame(linhas)["estrato"], pd.DataFrame(linhas)["conjunto"], margins=True, margins_name="total")
proporcoes.to_csv(os.path.join(SAIDA, "proporcoes.csv"))

caminho = os.path.join(SAIDA, "imagens.csv").replace("\\", "/")
imagens.to_csv(caminho, index=False)
print(imagens.drop_duplicates("id_nodulo").groupby(["fonte", "divisao"]).size().rename("nodulos"))
print("Nodulos da STN por dobra:", nodulos[nodulos["divisao"] == "treino"]["dobra"].value_counts().sort_index().to_dict())
print(proporcoes)
print("Divisao feita para", len(nodulos), "nodulos da STN.")
print("Salvo em:", caminho)
