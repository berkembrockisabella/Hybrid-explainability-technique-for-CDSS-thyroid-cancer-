# Etapa 2 do pipeline, parte 3: comparacao da rede (caixa-preta) com caixas-brancas. A rede classifica a
# imagem e aprende a propria representacao a partir dos pixels (s3); as caixas-brancas nao aprendem
# representacao -- recebem medidas radiomicas do recorte (s5), feitas por formulas fixas, sem o rotulo de
# malignidade. A comparacao mede o que se perde quando a representacao nao e aprendida.
#
#   rede             USFM ajustado + MLP, pronta do s3 (previsoes por nodulo, corte da validacao)
#   caixas-brancas   regressao logistica, arvore de decisao e RIPPER sobre a radiomica
#   controle         MLP sobre a radiomica, so descritiva -- separa o efeito da representacao do efeito do
#                    classificador: rede > MLP radiomica indica que o ganho vem da representacao aprendida
#   receita          treino = TN5000 + TN3K + treino_rede, cada imagem um exemplo; hiperparametro de complexidade e
#                    corte escolhidos pela acuracia balanceada dos nodulos da validacao (empate -> o mais
#                    simples); nodulo = media dos logitos (MLP e regressao) ou das probabilidades (arvore e
#                    RIPPER, sem logito finito); escala so na MLP e na regressao
#   testes           rede contra cada caixa-branca na acuracia balanceada do teste: teste t corrigido
#                    (Nadeau e Bengio, 2003) com Holm nas 3; rede contra a MLP radiomica so descritiva.
#                    As caixas-brancas nao sao comparadas entre si (regra de 15/10/2026)
#
# Roda sem GPU. Retoma de onde parou. Antes: s3_ajuste_fino.py (10 divisoes) e s5_radiomica.py. Saidas em
# data/processed/2_modelo/radiomica/: por_divisao/<repeticao>_modelos.csv, comparacao_por_divisao.csv,
# comparacao_resumo.csv e comparacao_testes.csv.

import os
import re
import time
import numpy as np
import pandas as pd
import wittgenstein as lw
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score, roc_curve
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RADIOMICA = "data/processed/2_modelo/radiomica.csv"
DIVISOES = "data/processed/1_preprocessamento/divisoes.csv"
PASTA_REDE = "data/processed/2_modelo/ajuste_fino"
PASTA = "data/processed/2_modelo/radiomica"
PASTA_DIVISOES = "data/processed/2_modelo/radiomica/por_divisao"
REPETICOES = list(range(10))
SEMENTE = 42
# modelo -> valores do hiperparametro de complexidade, do mais simples ao mais complexo. Grade ampliada em
# 18/11/2026: na primeira rodada a regressao escolheu C = 10 nas 10 divisoes e a arvore, profundidade 5 em 9 --
# o maior valor da grade, sinal de que as caixas-brancas estavam limitadas pela configuracao.
# RIPPER (18/11/2026): o hiperparametro e (classe descrita pelas regras, numero de faixas da discretizacao) --
# o RIPPER aprende regras para uma classe so; descrevendo o maligno, ficou em 0,575 (sensibilidade 0,30), e na
# divisao 0 descrever o benigno subiu a acuracia balanceada da validacao de 0,555 para 0,700. O numero de regras
# fica sem limite (escolhido nas 10 divisoes da primeira rodada)
HIPERPARAMETROS = {
    "mlp_radiomica": [(32,), (64,), (128,)],
    "regressao_logistica": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0],
    "arvore": [2, 3, 4, 5, 6, 7, 8],
    "ripper": [(1, 3), (0, 3), (1, 5), (0, 5), (1, 10), (0, 10)],
}
COM_LOGITO = ["mlp_radiomica", "regressao_logistica"]
MODELOS = list(HIPERPARAMETROS)
CAIXAS_BRANCAS = ["regressao_logistica", "arvore", "ripper"]

os.makedirs(PASTA_DIVISOES, exist_ok=True)
imagens = pd.read_csv(RADIOMICA)
COLUNAS = [c for c in imagens.columns if c.startswith("original_")]
X = imagens[COLUNAS].values.astype(np.float64)
y = imagens["mal"].astype(int).values
divisoes = pd.read_csv(DIVISOES)
print("Radiomica:", len(imagens), "imagens,", len(COLUNAS), "medidas,", imagens["falhou"].sum(), "falhas")
linhas_fixas = []

for repeticao in REPETICOES:
    semente = SEMENTE + repeticao
    conjunto = divisoes[divisoes["repeticao"] == repeticao].set_index("id_nodulo")["conjunto"]
    imagens["conjunto"] = imagens["id_nodulo"].map(conjunto)
    # TN5000 e TN3K: so treino -- toda base que nao e o ThyroidXL
    imagens.loc[imagens["fonte"] != "thyroidxl", "conjunto"] = "treino_rede"
    treino = np.where(imagens["conjunto"] == "treino_rede")[0]
    avaliados = np.where(imagens["conjunto"].isin(["validacao", "teste"]))[0]
    n_treino_nodulos = imagens.loc[treino, "id_nodulo"].nunique()

    # ---------- rede: desempenho a partir das previsoes do s3 ----------
    previsoes = pd.read_csv(os.path.join(PASTA_REDE, str(repeticao) + "_previsoes_mlp.csv"))
    teste = previsoes[previsoes["conjunto"] == "teste"]
    linhas_fixas.append({"repeticao": repeticao, "modelo": "rede", "hiperparametro": "128", "corte": previsoes["corte"].iloc[0],
        "ba_validacao": previsoes["ba_validacao"].iloc[0], "acuracia_balanceada": balanced_accuracy_score(teste["mal"], teste["maligno_mlp"]),
        "auc": roc_auc_score(teste["mal"], teste["logito_mlp"]), "sensibilidade": recall_score(teste["mal"], teste["maligno_mlp"], pos_label=1),
        "especificidade": recall_score(teste["mal"], teste["maligno_mlp"], pos_label=0), "malignos_previstos": teste["maligno_mlp"].mean(),
        "n_treino": n_treino_nodulos, "n_teste": len(teste)})

    caminho = os.path.join(PASTA_DIVISOES, str(repeticao) + "_modelos.csv")
    if os.path.exists(caminho):
        print("Ja feita: divisao", repeticao)
        continue
    print("===== divisao", repeticao, "| imagens: treino", len(treino), "| validacao e teste", len(avaliados))
    linhas = []

    for modelo, valores in HIPERPARAMETROS.items():
        inicio = time.time()
        melhor = None
        for valor in valores:
            if modelo == "mlp_radiomica":
                candidato = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=valor, early_stopping=True, max_iter=1000, random_state=semente))
            elif modelo == "regressao_logistica":
                candidato = make_pipeline(StandardScaler(), LogisticRegression(C=valor, max_iter=2000))
            elif modelo == "arvore":
                candidato = DecisionTreeClassifier(max_depth=valor, random_state=semente)
            else:
                candidato = lw.RIPPER(n_discretize_bins=valor[1], random_state=semente)
            if modelo == "ripper":
                candidato.fit(pd.DataFrame(X[treino], columns=COLUNAS), y[treino], pos_class=valor[0])
                prob = np.asarray(candidato.predict_proba(pd.DataFrame(X[avaliados], columns=COLUNAS)))[:, 1]
                # regras para o benigno: a probabilidade devolvida e a do benigno -- o escore de maligno e o complemento
                if valor[0] == 0:
                    prob = 1 - prob
            else:
                candidato.fit(X[treino], y[treino])
                prob = candidato.predict_proba(X[avaliados])[:, 1]
            por_imagem = imagens.loc[avaliados, ["id_nodulo", "conjunto", "mal"]].copy()
            if modelo in COM_LOGITO:
                prob = np.clip(prob, 1e-12, 1 - 1e-12)
                por_imagem["escore"] = np.log(prob) - np.log(1 - prob)
            else:
                por_imagem["escore"] = prob
            por_nodulo = por_imagem.groupby(["id_nodulo", "conjunto", "mal"], as_index=False)["escore"].mean()
            validacao = por_nodulo[por_nodulo["conjunto"] == "validacao"]
            fpr, tpr, cortes = roc_curve(validacao["mal"], validacao["escore"])
            ba = (tpr + 1 - fpr) / 2
            if melhor is None or ba.max() > melhor["ba_validacao"]:
                melhor = {"valor": valor, "ba_validacao": float(ba.max()), "corte": float(cortes[np.argmax(ba)]), "por_nodulo": por_nodulo}
        por_nodulo = melhor["por_nodulo"]
        por_nodulo["classe"] = (por_nodulo["escore"] >= melhor["corte"]).astype(int)
        teste = por_nodulo[por_nodulo["conjunto"] == "teste"]
        # "sem_limite" em vez de None: o pandas leria "None" de volta como celula vazia
        linhas.append({"repeticao": repeticao, "modelo": modelo, "hiperparametro": "sem_limite" if melhor["valor"] is None else str(melhor["valor"]),
            "corte": melhor["corte"], "ba_validacao": melhor["ba_validacao"], "acuracia_balanceada": balanced_accuracy_score(teste["mal"], teste["classe"]),
            "auc": roc_auc_score(teste["mal"], teste["escore"]), "sensibilidade": recall_score(teste["mal"], teste["classe"], pos_label=1),
            "especificidade": recall_score(teste["mal"], teste["classe"], pos_label=0), "malignos_previstos": teste["classe"].mean(),
            "n_treino": n_treino_nodulos, "n_teste": len(teste), "segundos": round(time.time() - inicio, 1)})
        print(modelo, "| hiperparametro", melhor["valor"], "| acuracia balanceada: validacao", round(melhor["ba_validacao"], 3), "teste", round(linhas[-1]["acuracia_balanceada"], 3), "|", linhas[-1]["segundos"], "s")
    pd.DataFrame(linhas).to_csv(caminho, index=False)

# ---------- juntar e resumir ----------
modelos = pd.concat([pd.read_csv(os.path.join(PASTA_DIVISOES, str(r) + "_modelos.csv"), keep_default_na=False) for r in REPETICOES], ignore_index=True)
resultados = pd.concat([pd.DataFrame(linhas_fixas), modelos], ignore_index=True)
resultados.to_csv(os.path.join(PASTA, "comparacao_por_divisao.csv"), index=False)
medidas = ["acuracia_balanceada", "auc", "sensibilidade", "especificidade", "malignos_previstos"]
resumo = resultados.groupby("modelo")[medidas].agg(["mean", "std"])
resumo.columns = [m + "_" + e for m, e in resumo.columns]
resumo.reset_index().to_csv(os.path.join(PASTA, "comparacao_resumo.csv"), index=False)

# ---------- testes: teste t corrigido; Holm so nas 3 comparacoes da rede com as caixas-brancas ----------
COMPARACOES = [("rede", m, "teste") for m in CAIXAS_BRANCAS] + [("rede", "mlp_radiomica", "descritiva")]
linhas_testes = []
for primeiro, segundo, papel in COMPARACOES:
    a = resultados[resultados["modelo"] == primeiro].set_index("repeticao")
    b = resultados[resultados["modelo"] == segundo].set_index("repeticao")
    diferencas = (a["acuracia_balanceada"] - b.loc[a.index, "acuracia_balanceada"]).values
    n = len(diferencas)
    razao = (a["n_teste"] / a["n_treino"]).mean()
    erro_padrao = np.sqrt((1 / n + razao) * diferencas.var(ddof=1))
    t = diferencas.mean() / erro_padrao if erro_padrao > 0 else 0.0
    critico = stats.t.ppf(0.975, df=n - 1)
    linhas_testes.append({"comparacao": primeiro + " - " + segundo, "papel": papel, "diferenca_media": diferencas.mean(),
        "ic95_inferior": diferencas.mean() - critico * erro_padrao, "ic95_superior": diferencas.mean() + critico * erro_padrao,
        "t": t, "p": 2 * stats.t.sf(abs(t), df=n - 1), "n_divisoes": n})
testes = pd.DataFrame(linhas_testes)
familia = testes[testes["papel"] == "teste"].sort_values("p")
m = len(familia)
testes.loc[familia.index, "p_holm"] = np.minimum(1.0, np.maximum.accumulate([(m - posicao) * p for posicao, p in enumerate(familia["p"])]))
testes["significativo_0_05"] = testes["p_holm"] < 0.05
testes.to_csv(os.path.join(PASTA, "comparacao_testes.csv"), index=False)

pd.set_option("display.width", 220)
print("Media nas divisoes (nodulos do teste do ThyroidXL):")
print(resultados.groupby("modelo")[medidas].agg(["mean", "std"]).round(3))
print("Hiperparametro escolhido:")
print(modelos.groupby("modelo")["hiperparametro"].value_counts())
print("Comparacoes (acuracia balanceada, teste t corrigido; Holm so nas 3 da rede com as caixas-brancas):")
print(testes.round(4).to_string(index=False))
print("Comparacao feita para", resultados[resultados["modelo"] == "rede"].shape[0], "divisoes.")
print("Salvo em:", PASTA)
