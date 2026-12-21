# Etapa 2 do pipeline (log do projeto, 26 e 27/10/2026), parte 2: a MLP sobre os vetores do USFM
# congelado e o modelo explicado; regressao logistica, arvore e RIPPER entram no lugar dela, sobre
# os mesmos vetores, so para comparar o desempenho -- sobre vetores abstratos as caixas-brancas nao
# sao legiveis, entao nao ha comparacao de transparencia. As caixas-brancas so sao comparadas com a
# MLP, nunca entre si (regra de 15/10/2026).
#
#   divisoes         10, as de data/processed/1_preprocessamento/divisoes.csv (ThyroidXL por paciente,
#                    60/20/20); o TN5000 entra inteiro no treino de todas
#   unidade          no treino, cada imagem e um exemplo, com o rotulo do seu nodulo; na validacao e no
#                    teste, a previsao do nodulo junta as suas imagens:
#                      MLP e regressao  media dos logitos -- decisao de 27/10/2026: o SHAP da etapa 3
#                                       explica o logito, e a media dos SHAP das imagens e o SHAP da
#                                       media dos logitos
#                      arvore e RIPPER  media das probabilidades -- a saida deles e uma fracao de folha ou
#                                       de regra, que pode ser 0 ou 1 e nao tem logito finito
#   hiperparametro   so o de complexidade, um por modelo (HIPERPARAMETROS), escolhido pela acuracia
#                    balanceada dos nodulos da validacao, ja com o corte ajustado; empate -> o primeiro
#                    da lista, o mais simples (decisao de 27/10/2026)
#   corte            o que maximiza a acuracia balanceada nos nodulos da validacao; e o unico
#                    tratamento do desbalanceamento (sem peso de classe)
#   MLP              scikit-learn com parada antecipada interna (10% do treino) -- limitacao declarada:
#                    esses 10% sao sorteados por imagem, entao imagens do mesmo nodulo podem cair dos
#                    dois lados da parada
#   escala           StandardScaler ajustado no treino, na MLP e na regressao (arvore e RIPPER nao precisam)
#   medidas          principal: acuracia balanceada dos nodulos do teste; secundaria: AUC; sensibilidade
#                    e especificidade so descritivas
#   teste            MLP contra cada caixa-branca na acuracia balanceada: teste t corrigido para
#                    reamostragem (Nadeau e Bengio, 2003), com Holm nas 3 comparacoes
#   repeticao        uma semente por divisao (SEMENTE + repeticao)
#
# Roda sem GPU. Retoma de onde parou: divisao ja gravada nao e refeita. Antes: s1_vetores.py. Saidas:
#   data/processed/2_modelo/por_divisao/<repeticao>_resultados.csv e <repeticao>_previsoes_mlp.csv
#   data/processed/2_modelo/resultados_por_divisao.csv, resumo.csv, testes.csv
#   data/processed/2_modelo/previsoes_mlp.csv  nodulos da validacao e do teste, para o SHAP e o dILP
#   models/2_modelo/mlp_<repeticao>.joblib       MLP de cada divisao (escala incluida), para o SHAP

import os
import time
import joblib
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

IMAGENS = "data/interim/4_preparacao/imagens.csv"
VETORES = "data/processed/2_modelo/vetores_usfm.npz"
DIVISOES = "data/processed/1_preprocessamento/divisoes.csv"
SAIDA = "data/processed/2_modelo"
PASTA_DIVISOES = "data/processed/2_modelo/por_divisao"
PASTA_MODELOS = "models/2_modelo"
REPETICOES = list(range(10))
SEMENTE = 42
# modelo -> valores do hiperparametro de complexidade, do mais simples ao mais complexo
HIPERPARAMETROS = {
    "mlp": [(32,), (64,), (128,)],
    "regressao_logistica": [0.01, 0.1, 1.0, 10.0],
    "arvore": [2, 3, 4, 5],
    "ripper": [3, 5, 10, None],
}
COM_LOGITO = ["mlp", "regressao_logistica"]
CAIXAS_BRANCAS = ["regressao_logistica", "arvore", "ripper"]

os.makedirs(PASTA_DIVISOES, exist_ok=True)
os.makedirs(PASTA_MODELOS, exist_ok=True)

# ---------- dados: uma linha por imagem, com o vetor do USFM ----------
imagens = pd.read_csv(IMAGENS, low_memory=False)[["fonte", "id_imagem", "id_nodulo", "mal"]]
arquivo = np.load(VETORES, allow_pickle=True)
posicao = pd.Series(np.arange(len(arquivo["id_imagem"])), index=arquivo["id_imagem"])
imagens = imagens[imagens["id_imagem"].isin(posicao.index)].reset_index(drop=True)
X = arquivo["vetores"][posicao.loc[imagens["id_imagem"]].values].astype(np.float64)
y = imagens["mal"].astype(int).values
COLUNAS = ["v" + str(i) for i in range(X.shape[1])]
divisoes = pd.read_csv(DIVISOES)
print("Imagens com vetor:", len(imagens), imagens["fonte"].value_counts().to_dict(), "| dimensao", X.shape[1])

for repeticao in REPETICOES:
    caminho_resultados = os.path.join(PASTA_DIVISOES, str(repeticao) + "_resultados.csv")
    if os.path.exists(caminho_resultados):
        print("Ja feita: divisao", repeticao)
        continue
    semente = SEMENTE + repeticao
    conjunto = divisoes[divisoes["repeticao"] == repeticao].set_index("id_nodulo")["conjunto"]
    imagens["conjunto"] = imagens["id_nodulo"].map(conjunto)
    imagens.loc[imagens["fonte"] == "tn5000", "conjunto"] = "treino_rede"
    treino = np.where(imagens["conjunto"] == "treino_rede")[0]
    avaliados = np.where(imagens["conjunto"].isin(["validacao", "teste"]))[0]
    n_treino_nodulos = imagens.loc[treino, "id_nodulo"].nunique()
    print("===== divisao", repeticao, "| imagens: treino", len(treino), "| validacao e teste", len(avaliados))
    linhas = []

    for modelo, valores in HIPERPARAMETROS.items():
        inicio = time.time()
        melhor = None
        for valor in valores:
            if modelo == "mlp":
                candidato = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=valor, early_stopping=True, max_iter=1000, random_state=semente))
            elif modelo == "regressao_logistica":
                candidato = make_pipeline(StandardScaler(), LogisticRegression(C=valor, max_iter=2000))
            elif modelo == "arvore":
                candidato = DecisionTreeClassifier(max_depth=valor, random_state=semente)
            else:
                candidato = lw.RIPPER(max_rules=valor, random_state=semente)
            # ---------- treino por imagem ----------
            if modelo == "ripper":
                candidato.fit(pd.DataFrame(X[treino], columns=COLUNAS), y[treino], pos_class=1)
                prob = np.asarray(candidato.predict_proba(pd.DataFrame(X[avaliados], columns=COLUNAS)))[:, 1]
            else:
                candidato.fit(X[treino], y[treino])
                prob = candidato.predict_proba(X[avaliados])[:, 1]
            # ---------- previsao do nodulo ----------
            por_imagem = imagens.loc[avaliados, ["id_nodulo", "conjunto", "mal"]].copy()
            if modelo in COM_LOGITO:
                prob = np.clip(prob, 1e-12, 1 - 1e-12)
                por_imagem["escore"] = np.log(prob) - np.log(1 - prob)
            else:
                por_imagem["escore"] = prob
            por_nodulo = por_imagem.groupby(["id_nodulo", "conjunto", "mal"], as_index=False)["escore"].mean()
            validacao = por_nodulo[por_nodulo["conjunto"] == "validacao"]
            # corte que maximiza a acuracia balanceada = (sensibilidade + especificidade) / 2 na validacao
            fpr, tpr, cortes = roc_curve(validacao["mal"], validacao["escore"])
            ba = (tpr + 1 - fpr) / 2
            if melhor is None or ba.max() > melhor["ba_validacao"]:
                melhor = {"valor": valor, "ba_validacao": float(ba.max()), "corte": float(cortes[np.argmax(ba)]), "modelo": candidato, "por_nodulo": por_nodulo}

        # ---------- desempenho no teste com o hiperparametro e o corte escolhidos ----------
        por_nodulo = melhor["por_nodulo"]
        por_nodulo["classe"] = (por_nodulo["escore"] >= melhor["corte"]).astype(int)
        teste = por_nodulo[por_nodulo["conjunto"] == "teste"]
        linhas.append({"repeticao": repeticao, "modelo": modelo, "hiperparametro": str(melhor["valor"]), "corte": melhor["corte"],
            "ba_validacao": melhor["ba_validacao"], "acuracia_balanceada": balanced_accuracy_score(teste["mal"], teste["classe"]),
            "auc": roc_auc_score(teste["mal"], teste["escore"]), "sensibilidade": recall_score(teste["mal"], teste["classe"], pos_label=1),
            "especificidade": recall_score(teste["mal"], teste["classe"], pos_label=0), "malignos_previstos": teste["classe"].mean(),
            "n_treino": n_treino_nodulos, "n_teste": len(teste), "segundos": round(time.time() - inicio, 1)})
        print(modelo, "| hiperparametro", melhor["valor"], "| acuracia balanceada: validacao", round(melhor["ba_validacao"], 3), "teste", round(linhas[-1]["acuracia_balanceada"], 3), "| AUC", round(linhas[-1]["auc"], 3), "|", linhas[-1]["segundos"], "s")

        # ---------- MLP: modelo e previsoes para o SHAP e o dILP ----------
        if modelo == "mlp":
            joblib.dump(melhor["modelo"], os.path.join(PASTA_MODELOS, "mlp_" + str(repeticao) + ".joblib"))
            previsoes = por_nodulo.rename(columns={"escore": "logito_mlp", "classe": "maligno_mlp"})
            previsoes.insert(0, "repeticao", repeticao)
            previsoes["corte"] = melhor["corte"]
            previsoes.to_csv(os.path.join(PASTA_DIVISOES, str(repeticao) + "_previsoes_mlp.csv"), index=False)

    # gravado por ultimo: a divisao so conta como feita com os 4 modelos prontos
    pd.DataFrame(linhas).to_csv(caminho_resultados, index=False)

# ---------- juntar as divisoes ----------
resultados = pd.concat([pd.read_csv(os.path.join(PASTA_DIVISOES, str(r) + "_resultados.csv")) for r in REPETICOES], ignore_index=True)
resultados.to_csv(os.path.join(SAIDA, "resultados_por_divisao.csv"), index=False)
previsoes = pd.concat([pd.read_csv(os.path.join(PASTA_DIVISOES, str(r) + "_previsoes_mlp.csv")) for r in REPETICOES], ignore_index=True)
previsoes.to_csv(os.path.join(SAIDA, "previsoes_mlp.csv"), index=False)
medidas = ["acuracia_balanceada", "auc", "sensibilidade", "especificidade", "malignos_previstos"]
resumo = resultados.groupby("modelo")[medidas].agg(["mean", "std"])
resumo.columns = [m + "_" + e for m, e in resumo.columns]
resumo.reset_index().to_csv(os.path.join(SAIDA, "resumo.csv"), index=False)

# ---------- testes: MLP contra cada caixa-branca, teste t corrigido + Holm ----------
linhas_testes = []
mlp = resultados[resultados["modelo"] == "mlp"].set_index("repeticao")
for modelo in CAIXAS_BRANCAS:
    outro = resultados[resultados["modelo"] == modelo].set_index("repeticao")
    diferencas = (mlp["acuracia_balanceada"] - outro.loc[mlp.index, "acuracia_balanceada"]).values
    n = len(diferencas)
    # correcao de Nadeau e Bengio: variancia multiplicada por (1/n + n_teste/n_treino), em nodulos
    razao = (mlp["n_teste"] / mlp["n_treino"]).mean()
    erro_padrao = np.sqrt((1 / n + razao) * diferencas.var(ddof=1))
    t = diferencas.mean() / erro_padrao if erro_padrao > 0 else 0.0
    critico = stats.t.ppf(0.975, df=n - 1)
    linhas_testes.append({"comparacao": "mlp - " + modelo, "diferenca_media": diferencas.mean(),
        "ic95_inferior": diferencas.mean() - critico * erro_padrao, "ic95_superior": diferencas.mean() + critico * erro_padrao,
        "t": t, "p": 2 * stats.t.sf(abs(t), df=n - 1), "n_divisoes": n})
testes = pd.DataFrame(linhas_testes)
# Holm: p ordenados, multiplicados por (m - posicao), com maximo acumulado
ordem = testes.sort_values("p")
m = len(ordem)
testes.loc[ordem.index, "p_holm"] = np.minimum(1.0, np.maximum.accumulate([(m - posicao) * p for posicao, p in enumerate(ordem["p"])]))
testes["significativo_0_05"] = testes["p_holm"] < 0.05
testes.to_csv(os.path.join(SAIDA, "testes.csv"), index=False)

pd.set_option("display.width", 220)
print("Media nas divisoes (nodulos do teste do ThyroidXL):")
print(resultados.groupby("modelo")[medidas].agg(["mean", "std"]).round(3))
print("Hiperparametro escolhido:")
print(resultados.groupby("modelo")["hiperparametro"].value_counts())
print("MLP contra cada caixa-branca (acuracia balanceada, teste t corrigido, Holm):")
print(testes.round(4).to_string(index=False))
print("Comparacao feita para", resultados["repeticao"].nunique(), "divisoes.")
print("Salvo em:", SAIDA)
