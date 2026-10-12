# Etapa 10 do protocolo v7 (investigacao depois do Grad-CAM, 09/10/2026): o excesso de
# classes suspeitas na base final (margem com extensao, foco puntiforme) vem do peso por
# classe usado no treino? Teste sem retreinar: muda so a regra que transforma a
# probabilidade do MobileNetV2 em classe.
#
# Regras (o treino com peso "balanced" multiplica cada classe por 1 / frequencia; desfazer
# isso e multiplicar a probabilidade pela frequencia da classe no treino da STN):
#   argmax   regra atual (focos: sim se p > 0,5)
#   prior    probabilidade x frequencia da classe -- desfaz o peso por inteiro (focos:
#            limiar pos_weight / (1 + pos_weight))
#   raiz     probabilidade x raiz da frequencia -- desfaz metade, na escala do log
# Cada regra e medida no F1 macro por nodulo (cv, teste interno e Stanford) e na
# distribuicao das classes previstas (cv e base final). Decisao so pela cv e pelo Stanford:
# a base final nao tem rotulo, e escolher a regra pela distribuicao dela seria ajustar o
# resultado ao que se espera ver.
#
# Roda sem GPU. Saida: data/processed/6_avaliacao/corte_de_decisao.csv.

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

PREVISOES = "data/processed/5_extratores/mobilenetv2_100_peso_lr0.0001/previsoes.csv"
IMAGENS = "data/interim/4_preparacao/imagens.csv"
SAIDA = "data/processed/6_avaliacao/corte_de_decisao.csv"
CABECAS = {"composition": 3, "echogenicity": 4, "margin": 3}
# rotulo ACR -> indice da cabeca, e de volta
MAPA_CLASSES = {"margin": {0: 0, 2: 1, 3: 2}}
MAPA_PONTOS = {"margin": {0: 0, 1: 2, 2: 3}}
FOCOS = ["foci_macro", "foci_punctate"]
CENARIOS = ["cv", "teste_interno", "teste_externo"]

imagens = pd.read_csv(IMAGENS, low_memory=False)
rotulos = imagens.drop_duplicates("id_nodulo").set_index("id_nodulo")
# frequencias por imagem, como no compute_class_weight do t1
treino = imagens[imagens["divisao"] == "treino"]
previsoes = pd.read_csv(PREVISOES, low_memory=False)
previsoes["cenario"] = np.where(previsoes["origem"] == "fora_da_dobra", "cv", previsoes["divisao"])
# mesma agregacao do v1 e do v2: imagens -> nodulo por semente -> media das sementes
nodulos = previsoes.groupby(["cenario", "id_nodulo", "semente"]).mean(numeric_only=True).groupby(["cenario", "id_nodulo"]).mean().reset_index()
fonte = rotulos.loc[nodulos["id_nodulo"], "fonte"].values

linhas = []
for caracteristica in list(CABECAS) + FOCOS:
    if caracteristica in CABECAS:
        n_classes = CABECAS[caracteristica]
        valores = treino[caracteristica].map(MAPA_CLASSES[caracteristica]) if caracteristica in MAPA_CLASSES else treino[caracteristica]
        frequencia = valores.dropna().astype(int).value_counts(normalize=True).reindex(range(n_classes), fill_value=0).values
        probabilidades = nodulos[["p_" + caracteristica + "_" + str(c) for c in range(n_classes)]].values
        regras = {"argmax": probabilidades, "prior": probabilidades * frequencia, "raiz": probabilidades * np.sqrt(frequencia)}
    else:
        positivos = treino[caracteristica].dropna().mean()
        peso_positivo = (1 - positivos) / positivos
        regras = {"argmax": 0.5, "prior": peso_positivo / (1 + peso_positivo), "raiz": np.sqrt(peso_positivo) / (1 + np.sqrt(peso_positivo))}

    for regra, valor in regras.items():
        if caracteristica in CABECAS:
            indice = valor.argmax(axis=1)
            previsto = pd.Series(indice).map(MAPA_PONTOS[caracteristica]).values if caracteristica in MAPA_PONTOS else indice
            limiar = np.nan
        else:
            previsto = (nodulos["p_" + caracteristica] > valor).astype(int).values
            limiar = valor
        linha = {"caracteristica": caracteristica, "regra": regra, "limiar_focos": limiar}
        for cenario in CENARIOS:
            no_cenario = (nodulos["cenario"] == cenario).values
            verdade = rotulos.loc[nodulos.loc[no_cenario, "id_nodulo"], caracteristica].values
            ok = ~pd.isna(verdade)
            linha["f1_" + cenario] = f1_score(verdade[ok].astype(int), previsto[no_cenario][ok], average="macro", zero_division=0)
        # fracao prevista de cada classe -- so a mais suspeita entra na tabela
        classe_suspeita = 3 if caracteristica == "margin" else (2 if caracteristica in ["composition", "echogenicity"] else 1)
        linha["classe_suspeita"] = classe_suspeita
        linha["fracao_cv"] = (previsto[(nodulos["cenario"] == "cv").values] == classe_suspeita).mean()
        for nome_fonte in ["thyroidxl", "tn5000"]:
            linha["fracao_" + nome_fonte] = (previsto[(nodulos["cenario"] == "base_final").values & (fonte == nome_fonte)] == classe_suspeita).mean()
        linhas.append(linha)

resultado = pd.DataFrame(linhas)
resultado.to_csv(SAIDA, index=False)
pd.set_option("display.width", 220)
print(resultado.round(3).to_string(index=False))
print("Corte de decisao avaliado para", resultado["caracteristica"].nunique(), "caracteristicas e", resultado["regra"].nunique(), "regras.")
print("Salvo em:", SAIDA)
