# Etapa 6 do pipeline: fidelidade das regras induzidas a rede (decisao de 11/11/2026: so estas duas medidas
# por enquanto).
#
#   fidelidade             fracao dos nodulos do teste em que a regra concorda com a decisao da rede
#   fidelidade_discorda    a mesma fracao, so nos nodulos do teste em que a rede discorda do radiologista (rede
#                          maligno sem suspeita alta, ou rede benigno com suspeita alta) -- e onde o nivel TR
#                          sozinho nao explica a rede, entao mostra se a explicacao vai alem de repetir o TR
# A regra vale por grupo (i1_inducao.py), e cada nodulo recebe a previsao do seu grupo (c2_mundo.py).
# Uma linha por divisao e condicao; o resumo e a media e o desvio nas divisoes.
#
# Roda sem GPU. Antes: i1_inducao.py. Saidas em data/processed/6_avaliacao/: fidelidade_por_divisao.csv e
# fidelidade_resumo.csv.

import os
import pandas as pd

NODULOS = "data/processed/4_conhecimento/nodulos.csv"
PREVISOES = "data/processed/5_inducao/previsoes_grupos.csv"
PASTA = "data/processed/6_avaliacao"

os.makedirs(PASTA, exist_ok=True)
nodulos = pd.read_csv(NODULOS)
previsoes = pd.read_csv(PREVISOES)[["repeticao", "condicao", "grupo", "maligno_regra"]]
teste = nodulos[nodulos["conjunto"] == "teste"].merge(previsoes, on=["repeticao", "condicao", "grupo"])
teste["concorda"] = (teste["maligno_regra"] == teste["maligno_mlp"]).astype(int)

linhas = []
for (repeticao, condicao), dados in teste.groupby(["repeticao", "condicao"]):
    discorda = dados[dados["discorda_radiologista"] == 1]
    linhas.append({"repeticao": repeticao, "condicao": condicao, "n_teste": len(dados), "fidelidade": dados["concorda"].mean(),
        "n_discorda": len(discorda), "fidelidade_discorda": discorda["concorda"].mean() if len(discorda) > 0 else 0.0})
resultado = pd.DataFrame(linhas)
resultado.to_csv(os.path.join(PASTA, "fidelidade_por_divisao.csv"), index=False)
resumo = resultado.groupby("condicao")[["fidelidade", "fidelidade_discorda"]].agg(["mean", "std"])
resumo.columns = [m + "_" + e for m, e in resumo.columns]
resumo.reset_index().to_csv(os.path.join(PASTA, "fidelidade_resumo.csv"), index=False)

print("Fidelidade no teste (media e desvio nas divisoes):")
print(resumo.round(3).to_string())
print("Fidelidade calculada para", len(resultado), "pares de divisao e condicao.")
print("Salvo em:", PASTA)
