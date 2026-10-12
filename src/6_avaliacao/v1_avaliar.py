# Etapa 9 do protocolo v7: avalia as rodadas do t1_treinar.py e aplica as regras de
# escolha (9.5) e de aceitacao (9.6).
#
# Por nodulo: probabilidade = media das suas imagens, por semente; previsao final = media
# das 3 sementes. Classe prevista = a de maior probabilidade (focos: sim se p > 0,5),
# convertida de volta para os pontos ACR.
#   cenario "cv"             previsoes fora da dobra (treino da STN) -- decide tudo
#   "teste_interno"          STN separada antes das dobras -- so relatado
#   "teste_externo"          Stanford -- so relatado
#
# Metrica: F1 macro por caracteristica (sklearn), IC de 95% por scipy.stats.bootstrap
# (reamostra nodulos) e desvio do F1 entre as sementes.
# 9.5 escolha: vence a maior media do F1 macro entre as caracteristicas, na cv. Rodadas a
#     menos de um desvio entre sementes do melhor contam como empate, e no empate fica a
#     mais simples (sem tratamento de desbalanceamento, depois menos parametros).
# 9.6 aceitacao: caracteristica aceita se o limite inferior do IC do F1 do vencedor, na
#     cv, ficar acima do F1 da melhor linha de base (etapa 7).
#
# Rodadas: todas as pastas de data/processed/5_extratores com config.json do t1 (as do
# desenho anterior ficam de fora), menos as com COM_STANFORD -- nelas o Stanford esta no
# treino e entraria na cv; essas so se comparam pelo v6_comparar_rodadas.py. Roda sem GPU.
# Adendo da 9.5 (11/10/2026): a escolha final entre configuracoes do extrator passou a
# priorizar as medidas fora da STN (v6_comparar_rodadas.py); o "vencedor" daqui e so o da
# regra original, pela cv, e fica relatado.
# Saidas em data/processed/6_avaliacao/: f1.csv, resumo_rodadas.csv, aceitacao.csv e
# confusao_vencedor.csv.

import os
import json
import numpy as np
import pandas as pd
from scipy.stats import bootstrap
from sklearn.metrics import f1_score, confusion_matrix

PASTA_RODADAS = "data/processed/5_extratores"
ROTULOS = "data/interim/4_preparacao/imagens.csv"
LINHAS_DE_BASE = "data/processed/5_extratores/melhores_linhas_de_base.csv"
SAIDA = "data/processed/6_avaliacao"
N_BOOTSTRAP = 1000
CABECAS = {"composition": 3, "echogenicity": 4, "shape": 2, "margin": 3}
# indice da cabeca -> pontos ACR
MAPA_PONTOS = {"shape": {0: 0, 1: 3}, "margin": {0: 0, 1: 2, 2: 3}}
FOCOS = ["foci_macro", "foci_rim", "foci_punctate"]
CARACTERISTICAS = list(CABECAS) + FOCOS
# parametros do backbone, em milhoes (timm; USFM e um ViT-B, cerca de 86) -- desempate
PARAMETROS = {"mobilenetv2_100.ra_in1k": 2.2, "densenet121.tv_in1k": 7.0, "efficientnet_b3.ra2_in1k": 10.7, "inception_v3.tv_in1k": 21.8, "usfm": 86.0}

os.makedirs(SAIDA, exist_ok=True)
rotulos = pd.read_csv(ROTULOS, low_memory=False).drop_duplicates("id_nodulo").set_index("id_nodulo")
linhas_de_base = pd.read_csv(LINHAS_DE_BASE).set_index("caracteristica")

rodadas = []
for pasta in sorted(os.listdir(PASTA_RODADAS)):
    caminho_config = os.path.join(PASTA_RODADAS, pasta, "config.json")
    if os.path.exists(caminho_config) and "desbalanceamento" in json.load(open(caminho_config)) and not json.load(open(caminho_config)).get("com_stanford", False) and os.path.exists(os.path.join(PASTA_RODADAS, pasta, "previsoes.csv")):
        rodadas.append(pasta)
print("Rodadas avaliadas:", rodadas)


def prever(tabela):
    # classe prevista por caracteristica, ja nos pontos ACR
    previsto = pd.DataFrame(index=tabela.index)
    for nome, n_classes in CABECAS.items():
        indice = tabela[["p_" + nome + "_" + str(c) for c in range(n_classes)]].values.argmax(axis=1)
        previsto[nome] = pd.Series(indice, index=tabela.index).map(MAPA_PONTOS[nome]) if nome in MAPA_PONTOS else indice
    for nome in FOCOS:
        previsto[nome] = (tabela["p_" + nome] > 0.5).astype(int)
    return previsto


linhas, resumo, confusoes = [], [], {}
for rodada in rodadas:
    config = json.load(open(os.path.join(PASTA_RODADAS, rodada, "config.json")))
    previsoes = pd.read_csv(os.path.join(PASTA_RODADAS, rodada, "previsoes.csv"), low_memory=False)
    previsoes = previsoes[previsoes["divisao"] != "base_final"]
    previsoes["cenario"] = np.where(previsoes["origem"] == "fora_da_dobra", "cv", previsoes["divisao"])
    por_semente = previsoes.groupby(["cenario", "id_nodulo", "semente"]).mean(numeric_only=True).reset_index()
    por_nodulo = por_semente.groupby(["cenario", "id_nodulo"]).mean(numeric_only=True).reset_index()
    previsto_nodulo = prever(por_nodulo)
    previsto_semente = prever(por_semente)

    medias_por_semente = {}
    for cenario in por_nodulo["cenario"].unique():
        no_cenario = (por_nodulo["cenario"] == cenario).values
        for caracteristica in CARACTERISTICAS:
            verdade = rotulos.loc[por_nodulo.loc[no_cenario, "id_nodulo"], caracteristica].values
            ok = ~pd.isna(verdade)
            verdade, previsto = verdade[ok].astype(int), previsto_nodulo.loc[no_cenario, caracteristica].values[ok]
            f1 = f1_score(verdade, previsto, average="macro", zero_division=0)
            ic = bootstrap((verdade, previsto), lambda v, p: f1_score(v, p, average="macro", zero_division=0), paired=True, vectorized=False, n_resamples=N_BOOTSTRAP, method="percentile", random_state=42).confidence_interval
            # F1 de cada semente (variacao do treino, que o bootstrap nao ve)
            f1_sementes = []
            for semente in sorted(por_semente["semente"].unique()):
                da_semente = ((por_semente["cenario"] == cenario) & (por_semente["semente"] == semente)).values
                v = rotulos.loc[por_semente.loc[da_semente, "id_nodulo"], caracteristica].values
                m = ~pd.isna(v)
                f1_semente = f1_score(v[m].astype(int), previsto_semente.loc[da_semente, caracteristica].values[m], average="macro", zero_division=0)
                f1_sementes.append(f1_semente)
                medias_por_semente.setdefault((cenario, semente), []).append(f1_semente)
            linhas.append({"rodada": rodada, "cenario": cenario, "caracteristica": caracteristica, "nodulos": int(ok.sum()), "f1": f1, "ic_inferior": ic.low, "ic_superior": ic.high, "dp_sementes": np.std(f1_sementes)})
            if cenario == "cv":
                confusoes[(rodada, caracteristica)] = (verdade, previsto)
    tabela_rodada = pd.DataFrame([l for l in linhas if l["rodada"] == rodada and l["cenario"] == "cv"])
    medias_cv = [np.mean(v) for (cenario, _), v in medias_por_semente.items() if cenario == "cv"]
    resumo.append({"rodada": rodada, "backbone": config["backbone"], "desbalanceamento": config["desbalanceamento"], "taxa_backbone": config["taxa_backbone"], "media_f1_cv": tabela_rodada["f1"].mean(), "dp_sementes": np.std(medias_cv)})
    print(rodada, ": media do F1 macro na cv", round(tabela_rodada["f1"].mean(), 3))

resultado = pd.DataFrame(linhas)
resultado.to_csv(os.path.join(SAIDA, "f1.csv"), index=False)

# ---------- 9.5 escolha entre rodadas ----------
resumo = pd.DataFrame(resumo).sort_values("media_f1_cv", ascending=False).reset_index(drop=True)
melhor = resumo.iloc[0]
resumo["empate_com_melhor"] = (melhor["media_f1_cv"] - resumo["media_f1_cv"]) < melhor["dp_sementes"]
resumo["parametros_m"] = resumo["backbone"].map(PARAMETROS)
empatadas = resumo[resumo["empate_com_melhor"]].copy()
empatadas["com_tratamento"] = empatadas["desbalanceamento"] != "nenhum"
vencedor = empatadas.sort_values(["com_tratamento", "parametros_m", "media_f1_cv"], ascending=[True, True, False]).iloc[0]["rodada"]
resumo["vencedor"] = resumo["rodada"] == vencedor
resumo.to_csv(os.path.join(SAIDA, "resumo_rodadas.csv"), index=False)

# ---------- 9.6 aceitacao das caracteristicas do vencedor ----------
cv_vencedor = resultado[(resultado["rodada"] == vencedor) & (resultado["cenario"] == "cv")].set_index("caracteristica")
aceitacao = pd.DataFrame({
    "f1_cv": cv_vencedor["f1"], "ic_inferior": cv_vencedor["ic_inferior"], "ic_superior": cv_vencedor["ic_superior"],
    "melhor_linha_de_base": linhas_de_base.loc[CARACTERISTICAS, "linha_de_base"], "f1_linha_de_base": linhas_de_base.loc[CARACTERISTICAS, "f1"],
})
aceitacao["aceita"] = aceitacao["ic_inferior"] > aceitacao["f1_linha_de_base"]
aceitacao.index.name = "caracteristica"
aceitacao.to_csv(os.path.join(SAIDA, "aceitacao.csv"))

linhas_confusao = []
for caracteristica in CARACTERISTICAS:
    verdade, previsto = confusoes[(vencedor, caracteristica)]
    classes = sorted(set(verdade) | set(previsto))
    matriz = confusion_matrix(verdade, previsto, labels=classes)
    for i, real in enumerate(classes):
        for j, prevista in enumerate(classes):
            linhas_confusao.append({"caracteristica": caracteristica, "real": real, "prevista": prevista, "nodulos": int(matriz[i, j])})
pd.DataFrame(linhas_confusao).to_csv(os.path.join(SAIDA, "confusao_vencedor.csv"), index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 20)
resultado["f1 [ic] dp"] = resultado["f1"].round(2).astype(str) + " [" + resultado["ic_inferior"].round(2).astype(str) + "; " + resultado["ic_superior"].round(2).astype(str) + "] " + resultado["dp_sementes"].round(2).astype(str)
for cenario in ["cv", "teste_interno", "teste_externo"]:
    print("===== cenario:", cenario)
    print(resultado[resultado["cenario"] == cenario].pivot_table(index="rodada", columns="caracteristica", values="f1 [ic] dp", aggfunc="first")[CARACTERISTICAS])
print("===== escolha (9.5)")
print(resumo[["rodada", "media_f1_cv", "dp_sementes", "empate_com_melhor", "vencedor"]].round(3))
print("===== aceitacao (9.6) do vencedor:", vencedor)
print(aceitacao.round(3))
print("Avaliacao feita para", len(rodadas), "rodadas.")
print("Salvo em:", SAIDA)
