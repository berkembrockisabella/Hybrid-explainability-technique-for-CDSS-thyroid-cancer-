# Investigacao de 09/10/2026 (etapas 2 e 3 do plano de melhoria do extrator, fora do
# protocolo v7): compara cada rodada do t1_treinar.py com a de referencia
# (mobilenetv2_100_peso_lr0.0001) em tres frentes, porque a cv sozinha nao mede o que
# acontece fora da STN:
#   cv         F1 macro por nodulo, previsoes fora da dobra, so nos nodulos da STN (mesma
#              conta do v1; nas rodadas COM_STANFORD o Stanford fica de fora daqui)
#   stanford   F1 macro no Stanford -- unica base fora da STN com rotulo de caracteristica.
#              Nas rodadas COM_STANFORD vem da previsao fora da dobra (o modelo viu outros
#              pacientes do Stanford): deixa de ser medida externa, e a coluna
#              stanford_no_treino marca isso
#   thyroidxl  nivel TR calculado contra o TR informado pela base (mesma conta do 10.3 do
#              v3): fracao igual, ate 1 nivel e diferenca media. So para rodadas com
#              PREVER_BASE_FINAL = True. Forma (regra geometrica) e foco periferico
#              (InceptionV3 congelada) vem do base_final.csv e sao iguais em todas as
#              rodadas, entao a diferenca entre rodadas vem so das 5 caracteristicas do extrator
# Tambem a fracao de margem com extensao prevista no ThyroidXL (30% na referencia, contra 3%
# de rotulo na STN).
#
# Roda sem GPU. Saida: data/processed/6_avaliacao/comparacao_rodadas.csv.

import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

PASTA_RODADAS = "data/processed/5_extratores"
IMAGENS = "data/interim/4_preparacao/imagens.csv"
BASE_FINAL = "data/processed/base_final.csv"
SAIDA = "data/processed/6_avaliacao/comparacao_rodadas.csv"
REFERENCIA = "mobilenetv2_100_peso_lr0.0001"
CABECAS = {"composition": 3, "echogenicity": 4, "shape": 2, "margin": 3}
MAPA_PONTOS = {"shape": {0: 0, 1: 3}, "margin": {0: 0, 1: 2, 2: 3}}
FOCOS = ["foci_macro", "foci_rim", "foci_punctate"]
CARACTERISTICAS = list(CABECAS) + FOCOS
# as que o extrator fornece para a base final (etapa 9.6 revisada)
DO_EXTRATOR = ["composition", "echogenicity", "margin", "foci_macro", "foci_punctate"]
PONTOS_FOCOS = {"foci_macro": 1, "foci_rim": 2, "foci_punctate": 3}

rotulos = pd.read_csv(IMAGENS, low_memory=False).drop_duplicates("id_nodulo").set_index("id_nodulo")
base = pd.read_csv(BASE_FINAL, low_memory=False).set_index("id_nodulo")

rodadas = []
for pasta in sorted(os.listdir(PASTA_RODADAS)):
    caminho_config = os.path.join(PASTA_RODADAS, pasta, "config.json")
    if os.path.exists(caminho_config) and "desbalanceamento" in json.load(open(caminho_config)) and os.path.exists(os.path.join(PASTA_RODADAS, pasta, "previsoes.csv")):
        rodadas.append(pasta)

linhas = []
for rodada in rodadas:
    previsoes = pd.read_csv(os.path.join(PASTA_RODADAS, rodada, "previsoes.csv"), low_memory=False)
    previsoes["cenario"] = np.where(previsoes["origem"] == "fora_da_dobra", "cv", previsoes["divisao"])
    # imagens -> nodulo por semente -> media das sementes (como no v1 e no v2)
    nodulos = previsoes.groupby(["cenario", "id_nodulo", "semente"]).mean(numeric_only=True).groupby(["cenario", "id_nodulo"]).mean().reset_index()
    fonte = rotulos.loc[nodulos["id_nodulo"], "fonte"].values
    previsto = pd.DataFrame(index=nodulos.index)
    for nome, n_classes in CABECAS.items():
        indice = nodulos[["p_" + nome + "_" + str(c) for c in range(n_classes)]].values.argmax(axis=1)
        previsto[nome] = pd.Series(indice, index=nodulos.index).map(MAPA_PONTOS[nome]) if nome in MAPA_PONTOS else indice
    for nome in FOCOS:
        previsto[nome] = (nodulos["p_" + nome] > 0.5).astype(int)

    linha = {"rodada": rodada, "stanford_no_treino": bool(((nodulos["cenario"] == "cv").values & (fonte == "stanford")).any())}
    mascaras = {"cv": (nodulos["cenario"] == "cv").values & (fonte == "stn"), "stanford": (fonte == "stanford") & nodulos["cenario"].isin(["cv", "teste_externo"]).values}
    for rotulo_cenario, no_cenario in mascaras.items():
        f1s = []
        for caracteristica in CARACTERISTICAS:
            verdade = rotulos.loc[nodulos.loc[no_cenario, "id_nodulo"], caracteristica].values
            ok = ~pd.isna(verdade)
            f1 = f1_score(verdade[ok].astype(int), previsto.loc[no_cenario, caracteristica].values[ok], average="macro", zero_division=0)
            linha["f1_" + rotulo_cenario + "_" + caracteristica] = f1
            f1s.append(f1)
        linha["f1_" + rotulo_cenario + "_media"] = np.mean(f1s)

    # ---------- nivel TR no ThyroidXL ----------
    na_base = (nodulos["cenario"] == "base_final").values
    if na_base.any():
        tabela = previsto.loc[na_base, DO_EXTRATOR].set_index(nodulos.loc[na_base, "id_nodulo"].values)
        tabela = tabela.join(base[["fonte", "shape", "foci_rim"]], how="inner")
        tabela["tirads_informado"] = rotulos.loc[tabela.index, "tirads_informado"].values
        pontos = tabela["composition"] + tabela["echogenicity"] + tabela["shape"] + tabela["margin"]
        for coluna, valor in PONTOS_FOCOS.items():
            pontos = pontos + valor * tabela[coluna]
        tabela["tr_calculado"] = np.select([pontos <= 1, pontos == 2, pontos == 3, pontos <= 6], [1, 2, 3, 4], 5)
        xl = tabela[(tabela["fonte"] == "thyroidxl") & tabela["tirads_informado"].notna()]
        linha["tr_xl_igual"] = (xl["tr_calculado"] == xl["tirads_informado"]).mean()
        linha["tr_xl_ate_1"] = ((xl["tr_calculado"] - xl["tirads_informado"]).abs() <= 1).mean()
        linha["tr_xl_diferenca_media"] = (xl["tr_calculado"] - xl["tirads_informado"]).mean()
        linha["tr_xl_f1_macro"] = f1_score(xl["tirads_informado"].astype(int), xl["tr_calculado"], average="macro")
        for fonte in ["thyroidxl", "tn5000"]:
            linha["extensao_" + fonte] = (tabela.loc[tabela["fonte"] == fonte, "margin"] == 3).mean()
    linhas.append(linha)

resultado = pd.DataFrame(linhas)
# diferenca para a referencia nas medidas principais
principais = ["f1_cv_media", "f1_stanford_media", "tr_xl_igual", "tr_xl_ate_1", "tr_xl_diferenca_media"]
referencia = resultado.set_index("rodada").loc[REFERENCIA]
for coluna in principais:
    if coluna in resultado:
        resultado["dif_" + coluna] = resultado[coluna] - referencia[coluna]
resultado.to_csv(SAIDA, index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(resultado[["rodada", "stanford_no_treino"] + [c for c in principais + ["extensao_thyroidxl", "extensao_tn5000"] if c in resultado]].round(3).to_string(index=False))
print("F1 no Stanford por caracteristica:")
print(resultado.set_index("rodada")[["f1_stanford_" + c for c in CARACTERISTICAS]].round(2).to_string())
print("Comparacao feita para", len(resultado), "rodadas.")
print("Salvo em:", SAIDA)
