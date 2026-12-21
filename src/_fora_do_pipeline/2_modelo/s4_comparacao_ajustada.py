# Etapa 2 do pipeline, parte 4: comparacao de desempenho da MLP com ajuste fino parcial (s3) com as
# caixas-brancas. Aprovada em 28/10/2026, depois do piloto do s3.
#
#   caixas-brancas  regressao logistica, arvore e RIPPER sobre os vetores do USFM ajustado de cada divisao
#                   (s3) -- arvore e RIPPER nao tem gradiente e nao conseguem ajustar o USFM; a
#                   representacao foi ajustada pela MLP, o que favorece a MLP e fica declarado
#   receita         a mesma do s2: treino = TN5000 + treino_rede, cada imagem um exemplo; hiperparametro
#                   de complexidade e corte escolhidos pela acuracia balanceada dos nodulos da validacao
#                   (empate -> o mais simples); nodulo = media dos logitos (regressao) ou das
#                   probabilidades (arvore e RIPPER, sem logito finito); escala so na regressao
#   MLP ajustada    vem pronta do s3 (previsoes por nodulo, corte da validacao)
#   testes          MLP ajustada contra cada caixa-branca na acuracia balanceada do teste: teste t corrigido
#                   (Nadeau e Bengio, 2003) com Holm nas 3 comparacoes; MLP ajustada contra MLP congelada
#                   (s2) so descritiva, fora do Holm -- mostra o ganho do ajuste fino
#
# Roda sem GPU. Retoma de onde parou. Antes: s3_ajuste_fino.py (10 divisoes) e s2_comparacao.py. Saidas
# em data/processed/2_modelo/ajuste_fino/: por_divisao/<repeticao>_caixas_brancas.csv,
# comparacao_por_divisao.csv, comparacao_resumo.csv e comparacao_testes.csv.

import os
import time
import numpy as np
import pandas as pd
import wittgenstein as lw
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

IMAGENS = "data/interim/4_preparacao/imagens.csv"
DIVISOES = "data/processed/1_preprocessamento/divisoes.csv"
PASTA = "data/processed/2_modelo/ajuste_fino"
PASTA_DIVISOES = "data/processed/2_modelo/ajuste_fino/por_divisao"
CONGELADO = "data/processed/2_modelo/resultados_por_divisao.csv"
REPETICOES = list(range(10))
SEMENTE = 42
HIPERPARAMETROS = {
    "regressao_logistica": [0.01, 0.1, 1.0, 10.0],
    "arvore": [2, 3, 4, 5],
    "ripper": [3, 5, 10, None],
}
CAIXAS_BRANCAS = list(HIPERPARAMETROS)

os.makedirs(PASTA_DIVISOES, exist_ok=True)
imagens = pd.read_csv(IMAGENS, low_memory=False)
imagens = imagens[imagens["fonte"].isin(["thyroidxl", "tn5000"])][["fonte", "id_imagem", "id_nodulo", "mal"]].reset_index(drop=True)
y = imagens["mal"].astype(int).values
divisoes = pd.read_csv(DIVISOES)
linhas_mlp = []

for repeticao in REPETICOES:
    semente = SEMENTE + repeticao
    conjunto = divisoes[divisoes["repeticao"] == repeticao].set_index("id_nodulo")["conjunto"]
    imagens["conjunto"] = imagens["id_nodulo"].map(conjunto)
    imagens.loc[imagens["fonte"] == "tn5000", "conjunto"] = "treino_rede"
    treino = np.where(imagens["conjunto"] == "treino_rede")[0]
    avaliados = np.where(imagens["conjunto"].isin(["validacao", "teste"]))[0]
    n_treino_nodulos = imagens.loc[treino, "id_nodulo"].nunique()

    # ---------- MLP ajustada: desempenho a partir das previsoes do s3 ----------
    previsoes = pd.read_csv(os.path.join(PASTA, str(repeticao) + "_previsoes_mlp.csv"))
    teste = previsoes[previsoes["conjunto"] == "teste"]
    linhas_mlp.append({"repeticao": repeticao, "modelo": "mlp_ajuste_fino", "hiperparametro": "128", "corte": previsoes["corte"].iloc[0],
        "ba_validacao": previsoes["ba_validacao"].iloc[0], "acuracia_balanceada": balanced_accuracy_score(teste["mal"], teste["maligno_mlp"]),
        "auc": roc_auc_score(teste["mal"], teste["logito_mlp"]), "sensibilidade": recall_score(teste["mal"], teste["maligno_mlp"], pos_label=1),
        "especificidade": recall_score(teste["mal"], teste["maligno_mlp"], pos_label=0), "malignos_previstos": teste["maligno_mlp"].mean(),
        "n_treino": n_treino_nodulos, "n_teste": len(teste)})

    caminho = os.path.join(PASTA_DIVISOES, str(repeticao) + "_caixas_brancas.csv")
    if os.path.exists(caminho):
        print("Ja feita: divisao", repeticao)
        continue
    # ---------- vetores do USFM ajustado nesta divisao ----------
    arquivo = np.load(os.path.join(PASTA, str(repeticao) + "_vetores.npz"), allow_pickle=True)
    posicao = pd.Series(np.arange(len(arquivo["id_imagem"])), index=arquivo["id_imagem"])
    X = arquivo["vetores"][posicao.loc[imagens["id_imagem"]].values].astype(np.float64)
    COLUNAS = ["v" + str(i) for i in range(X.shape[1])]
    print("===== divisao", repeticao, "| imagens: treino", len(treino), "| validacao e teste", len(avaliados))
    linhas = []

    for modelo, valores in HIPERPARAMETROS.items():
        inicio = time.time()
        melhor = None
        for valor in valores:
            if modelo == "regressao_logistica":
                candidato = make_pipeline(StandardScaler(), LogisticRegression(C=valor, max_iter=2000))
            elif modelo == "arvore":
                candidato = DecisionTreeClassifier(max_depth=valor, random_state=semente)
            else:
                candidato = lw.RIPPER(max_rules=valor, random_state=semente)
            if modelo == "ripper":
                candidato.fit(pd.DataFrame(X[treino], columns=COLUNAS), y[treino], pos_class=1)
                prob = np.asarray(candidato.predict_proba(pd.DataFrame(X[avaliados], columns=COLUNAS)))[:, 1]
            else:
                candidato.fit(X[treino], y[treino])
                prob = candidato.predict_proba(X[avaliados])[:, 1]
            por_imagem = imagens.loc[avaliados, ["id_nodulo", "conjunto", "mal"]].copy()
            if modelo == "regressao_logistica":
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
caixas = pd.concat([pd.read_csv(os.path.join(PASTA_DIVISOES, str(r) + "_caixas_brancas.csv"), keep_default_na=False) for r in REPETICOES], ignore_index=True)
resultados = pd.concat([pd.DataFrame(linhas_mlp), caixas], ignore_index=True)
congelada = pd.read_csv(CONGELADO, keep_default_na=False)
congelada = congelada[congelada["modelo"] == "mlp"].assign(modelo="mlp_congelada")
resultados = pd.concat([resultados, congelada[[c for c in resultados.columns if c in congelada.columns]]], ignore_index=True)
resultados.to_csv(os.path.join(PASTA, "comparacao_por_divisao.csv"), index=False)
medidas = ["acuracia_balanceada", "auc", "sensibilidade", "especificidade", "malignos_previstos"]
resumo = resultados.groupby("modelo")[medidas].agg(["mean", "std"])
resumo.columns = [m + "_" + e for m, e in resumo.columns]
resumo.reset_index().to_csv(os.path.join(PASTA, "comparacao_resumo.csv"), index=False)

# ---------- testes: teste t corrigido; Holm so nas 3 caixas-brancas ----------
linhas_testes = []
mlp = resultados[resultados["modelo"] == "mlp_ajuste_fino"].set_index("repeticao")
for modelo in CAIXAS_BRANCAS + ["mlp_congelada"]:
    outro = resultados[resultados["modelo"] == modelo].set_index("repeticao")
    diferencas = (mlp["acuracia_balanceada"] - outro.loc[mlp.index, "acuracia_balanceada"]).values
    n = len(diferencas)
    razao = (mlp["n_teste"] / mlp["n_treino"]).mean()
    erro_padrao = np.sqrt((1 / n + razao) * diferencas.var(ddof=1))
    t = diferencas.mean() / erro_padrao if erro_padrao > 0 else 0.0
    critico = stats.t.ppf(0.975, df=n - 1)
    linhas_testes.append({"comparacao": "mlp_ajuste_fino - " + modelo, "papel": "descritiva" if modelo == "mlp_congelada" else "teste",
        "diferenca_media": diferencas.mean(), "ic95_inferior": diferencas.mean() - critico * erro_padrao, "ic95_superior": diferencas.mean() + critico * erro_padrao,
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
print(caixas.groupby("modelo")["hiperparametro"].value_counts())
print("MLP ajustada contra cada modelo (acuracia balanceada, teste t corrigido; Holm so nas caixas-brancas):")
print(testes.round(4).to_string(index=False))
print("Comparacao feita para", mlp.shape[0], "divisoes.")
print("Salvo em:", PASTA)
