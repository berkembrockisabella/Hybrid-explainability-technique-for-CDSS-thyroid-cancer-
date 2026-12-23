# Etapa 6 do pipeline: fidelidade das regras induzidas a rede. Desenho de 21/12/2026, escolhido depois de ver os
# resultados de 15/12/2026 no teste -- na dissertacao, o novo resultado no teste e "avaliacao apos revisao".
#
#   fidelidade_balanceada      (principal) media da concordancia nos nodulos que a rede chama de maligno e nos que
#                              ela chama de benigno -- dizer sempre benigno ja da 0,65 na simples, mas 0,5 aqui
#   fidelidade                 (secundaria) fracao dos nodulos em que a regra concorda com a rede
#   fidelidade_balanceada_tr4  a balanceada so nos nodulos TR4 -- ali o nivel TR e igual para todos, entao so a
#                              atencao da rede pode separar os casos. Substitui os nodulos discordantes, que eram
#                              definidos contra o TR5 e davam zero, por construcao, a qualquer regra perto do TR5
#
# Referencias fixas, sem inducao: trivial (sempre benigno, a classe mais frequente da rede), tr5 (maligno se
# suspeita alta) e interior (maligno se a regiao mais relevante e o interior).
# Comparacao principal: completo contra especialista, na fidelidade balanceada, teste t corrigido para
# reamostragem (Nadeau e Bengio, 2003). As diferencas contra tr5 e interior sao so descritivas, com IC de 95%.
# A regra vale por grupo (i1_inducao.py), e cada nodulo recebe a previsao do seu grupo (c2_mundo.py).
#
# CONJUNTO fica em "validacao" ate o protocolo ser congelado no log; depois, "teste", uma unica vez. Na validacao
# o valor e otimista: a regra foi escolhida nos mesmos nodulos.
#
# Roda sem GPU. Antes: i1_inducao.py. Saidas em data/processed/6_avaliacao_balanceada/ (os resultados de 15/12/2026
# continuam em data/processed/6_avaliacao/): fidelidade_por_divisao_<conjunto>.csv, fidelidade_resumo_<conjunto>.csv
# e comparacoes_<conjunto>.csv.

import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score

CONJUNTO = "validacao"
NODULOS = "data/processed/4_conhecimento/nodulos.csv"
GRUPOS = "data/processed/4_conhecimento/grupos.csv"
DIVISOES = "data/processed/1_preprocessamento/divisoes.csv"
PREVISOES = "data/processed/5_inducao_discreta/previsoes_grupos.csv"
PASTA = "data/processed/6_avaliacao_balanceada"
MEDIDAS = ["fidelidade_balanceada", "fidelidade", "fidelidade_balanceada_tr4"]
# a primeira e a comparacao principal; as outras sao descritivas
COMPARACOES = [("completo", "especialista", "principal"), ("completo", "tr5", "descritiva"), ("completo", "interior", "descritiva")]

os.makedirs(PASTA, exist_ok=True)
nodulos = pd.read_csv(NODULOS)
nodulos = nodulos[nodulos["conjunto"] == CONJUNTO]
previsoes = pd.read_csv(PREVISOES)[["repeticao", "condicao", "extracao", "grupo", "maligno_regra"]]
divisoes = pd.read_csv(DIVISOES)

# ---------- referencias fixas: saem dos fatos da condicao completa, que tem o SHAP e o nivel TR ----------
fatos = pd.read_csv(GRUPOS)[["repeticao", "condicao", "grupo", "fatos"]]
completo = nodulos[nodulos["condicao"] == "completo"].merge(fatos, on=["repeticao", "condicao", "grupo"])
completo["tr4"] = completo["fatos"].str.contains("suspeita_moderada").astype(int)
completo["trivial"] = 0
completo["tr5"] = completo["fatos"].str.contains("suspeita_alta").astype(int)
completo["interior"] = completo["fatos"].str.contains("rel_alta(G,interior)", regex=False).astype(int)
referencias = completo.melt(id_vars=["repeticao", "id_nodulo", "maligno_mlp"], value_vars=["trivial", "tr5", "interior"], var_name="regra", value_name="maligno_regra")
referencias["extracao"] = "fixa"

# ---------- regras induzidas ----------
induzidas = nodulos.merge(previsoes, on=["repeticao", "condicao", "grupo"]).rename(columns={"condicao": "regra"})
colunas = ["repeticao", "regra", "extracao", "id_nodulo", "maligno_mlp", "maligno_regra"]
todas = pd.concat([induzidas[colunas], referencias[colunas]], ignore_index=True)
todas = todas.merge(completo[["repeticao", "id_nodulo", "tr4"]], on=["repeticao", "id_nodulo"])

linhas = []
for (repeticao, regra, extracao), dados in todas.groupby(["repeticao", "regra", "extracao"]):
    so_tr4 = dados[dados["tr4"] == 1]
    linhas.append({"repeticao": repeticao, "regra": regra, "extracao": extracao, "n": len(dados), "n_tr4": len(so_tr4),
        "fidelidade_balanceada": balanced_accuracy_score(dados["maligno_mlp"], dados["maligno_regra"]),
        "fidelidade": (dados["maligno_mlp"] == dados["maligno_regra"]).mean(),
        "fidelidade_balanceada_tr4": balanced_accuracy_score(so_tr4["maligno_mlp"], so_tr4["maligno_regra"])})
resultado = pd.DataFrame(linhas)
resultado.to_csv(os.path.join(PASTA, "fidelidade_por_divisao_" + CONJUNTO + ".csv"), index=False)
resumo = resultado.groupby(["extracao", "regra"])[MEDIDAS].agg(["mean", "std"])
resumo.columns = [m + "_" + e for m, e in resumo.columns]
resumo.reset_index().to_csv(os.path.join(PASTA, "fidelidade_resumo_" + CONJUNTO + ".csv"), index=False)

# ---------- comparacoes pareadas por divisao, na fidelidade balanceada ----------
# razao avaliacao/treino so com o ThyroidXL: o TN5000 e a TN3K ficam fixos no treino, nao sao reamostrados
tamanhos = divisoes.groupby("conjunto").size()
razao = tamanhos[CONJUNTO] / tamanhos["treino_rede"]
principais = resultado[resultado["extracao"].isin(["discreta", "fixa"])].pivot(index="repeticao", columns="regra", values="fidelidade_balanceada")
linhas_comparacoes = []
for primeira, segunda, papel in COMPARACOES:
    diferencas = (principais[primeira] - principais[segunda]).values
    n = len(diferencas)
    erro_padrao = np.sqrt((1 / n + razao) * diferencas.var(ddof=1))
    critico = stats.t.ppf(0.975, df=n - 1)
    # p so na comparacao principal -- as descritivas ficam no IC
    p = 2 * stats.t.sf(abs(diferencas.mean() / erro_padrao), df=n - 1) if papel == "principal" and erro_padrao > 0 else np.nan
    linhas_comparacoes.append({"comparacao": primeira + " - " + segunda, "papel": papel, "diferenca_media": diferencas.mean(),
        "ic95_inferior": diferencas.mean() - critico * erro_padrao, "ic95_superior": diferencas.mean() + critico * erro_padrao, "p": p, "n_divisoes": n})
comparacoes = pd.DataFrame(linhas_comparacoes)
comparacoes.to_csv(os.path.join(PASTA, "comparacoes_" + CONJUNTO + ".csv"), index=False)

pd.set_option("display.width", 220)
print("Conjunto avaliado:", CONJUNTO)
print("Fidelidade (media e desvio nas divisoes):")
print(resumo.round(3).to_string())
print("Diferencas na fidelidade balanceada (teste t corrigido):")
print(comparacoes.round(4).to_string(index=False))
print("Fidelidade calculada para", len(resultado), "combinacoes de divisao, regra e extracao.")
print("Salvo em:", PASTA)
