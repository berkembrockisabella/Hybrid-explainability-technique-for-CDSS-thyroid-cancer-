# Etapa 1 (pre-processamento): divisoes do ThyroidXL em treino, validacao e teste.
#
#   N_REPETICOES divisoes, cada uma por paciente (grupo) e estratificada pelo rotulo (mal):
#     teste        1 de 5 dobras (20%)
#     validacao    1 de 4 dobras do que sobra (20% do total): corte da rede e inducao do dILP
#     treino_rede  o resto (60%): ajuste dos pesos da rede
#   semente SEMENTE + repeticao nos dois sorteios
# O TN5000 nao entra aqui: fica inteiro no treino (os scripts da etapa 2 o juntam ao treino_rede).
# Reproduz as divisoes usadas desde 15/10/2026 (conferido em 11/11/2026: 0 diferencas em 40.930 linhas).
#
# Roda sem GPU. Entrada: data/interim/2_preprocessamento/thyroidxl.csv (p1).
# Saida: data/processed/1_preprocessamento/divisoes.csv (uma linha por nodulo e repeticao).

import os
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ENTRADA = "data/interim/2_preprocessamento/thyroidxl.csv"
SAIDA = "data/processed/1_preprocessamento/divisoes.csv"
N_REPETICOES = 10
SEMENTE = 42

os.makedirs(os.path.dirname(SAIDA), exist_ok=True)
# uma linha por nodulo, na ordem do p1 -- a ordem muda o sorteio
nodulos = pd.read_csv(ENTRADA).drop_duplicates("id_nodulo")[["fonte", "id_nodulo", "grupo", "mal"]].reset_index(drop=True)
linhas = []
for repeticao in range(N_REPETICOES):
    _, indices_teste = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMENTE + repeticao).split(nodulos, nodulos["mal"], groups=nodulos["grupo"]))
    teste = set(nodulos.loc[indices_teste, "id_nodulo"])
    treino = nodulos[~nodulos["id_nodulo"].isin(teste)].reset_index(drop=True)
    _, indices_validacao = next(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEMENTE + repeticao).split(treino, treino["mal"], groups=treino["grupo"]))
    validacao = set(treino.loc[indices_validacao, "id_nodulo"])
    for _, row in nodulos.iterrows():
        if row["id_nodulo"] in teste:
            conjunto = "teste"
        elif row["id_nodulo"] in validacao:
            conjunto = "validacao"
        else:
            conjunto = "treino_rede"
        linhas.append({"fonte": row["fonte"], "repeticao": repeticao, "id_nodulo": row["id_nodulo"], "grupo": row["grupo"], "conjunto": conjunto})

divisoes = pd.DataFrame(linhas)
divisoes.to_csv(SAIDA, index=False)

# conferencias: tamanhos, fracao de malignos e nenhum paciente em dois conjuntos
divisoes = divisoes.merge(nodulos[["id_nodulo", "mal"]], on="id_nodulo")
resumo = divisoes.groupby("conjunto").agg(nodulos=("id_nodulo", "size"), malignos=("mal", "mean"))
resumo["nodulos"] = resumo["nodulos"] / N_REPETICOES
print("Media nas repeticoes:")
print(resumo.round(3))
print("Pacientes em dois conjuntos (deve ser 0):", int((divisoes.groupby(["repeticao", "grupo"])["conjunto"].nunique() > 1).sum()))
print("Salvo em:", SAIDA)
