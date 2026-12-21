# Etapa 5 do pipeline: inducao das regras que explicam a rede, com o DILP-Core (reimplementacao do dILP de
# Evans e Grefenstette, 2018). Desenho de 11/11/2026.
#
#   mundo        grupos do c2_mundo.py: cada grupo e uma constante; mais as 3 regioes quando a condicao usa o
#                SHAP. Fatos do grupo (rel_*, suspeita_*) e fatos fixos (conteudo, contorno, vizinhanca)
#   alvo         maligno(G) = decisao da rede; rotulo do grupo = fracao dos nodulos da validacao que a rede chama
#                de maligno; peso = numero desses nodulos (alteracao na perda do DILP-Core, 11/11/2026) -- sem o
#                peso, um grupo de 3 nodulos pesaria igual a um de 200. Grupo so do teste fica sem rotulo
#   template     o do DILP-Core (run.py), com dois ajustes de memoria (17/11/2026): um predicado auxiliar aux(X, Y)
#                com uma clausula so de predicados do mundo; o alvo com duas clausulas ("ou"): uma so com
#                predicados do mundo, outra com 1 variavel extra e que pode usar o auxiliar. Toda clausula tem 2
#                atomos no corpo e so variaveis. Piloto (divisao 0): AUXILIARES = ["aux", "aux2"] mede 2
#                Ajustes: o auxiliar sem variavel extra (VARIAVEIS_AUX = 0; no run.py e 1) e 3 passos de
#                encadeamento (no run.py, 10) -- com os valores do run.py a condicao completa (21 constantes, 867
#                clausulas candidatas no auxiliar) passou de 3,8 GB antes do primeiro passo; com os ajustes, 1,6 GB.
#                A regra do exemplo (aux(X, R) <- rel_alta(X, R), conteudo(R)) nao usa variavel extra, e 3 passos
#                bastam para alvo <- auxiliar <- fatos
#   treino       o do DILP-Core: RMSProp, taxa 0,05, PASSOS passos; a perda e anotada a cada 50 passos -- o piloto
#                usa essa curva para confirmar que PASSOS basta
#   sementes     SEMENTES inicializacoes; fica a de menor perda na validacao (11/11/2026) -- com um sorteio so,
#                uma regra ruim por minimo local pareceria defeito do mundo
#   regra        em cada predicado, o par de clausulas de maior peso; aplicada como logica pura (pesos 0/1) aos
#                fatos de todos os grupos, inclusive os so do teste -- a previsao do grupo vale para os seus nodulos
#
# O DILP-Core imprime muito a cada passo; a saida dele e descartada (so os prints deste script aparecem).
# Roda sem GPU (TensorFlow). Retoma de onde parou. Antes: c2_mundo.py. Saidas em data/processed/5_inducao/:
#   por_divisao/<repeticao>_<condicao>_regras.csv, _grupos.csv e _perdas.csv; regras.csv, previsoes_grupos.csv e perdas.csv

import os
import io
import sys
import time
import contextlib
import numpy as np
import pandas as pd
import tensorflow as tf

sys.path.append("third_party/DILP-Core")
from src.core import Atom, Term
from src.ilp import Language_Frame, Program_Template, Rule_Template
from src.dilp import DILP

GRUPOS = "data/processed/4_conhecimento/grupos.csv"
FATOS_FIXOS = "data/processed/4_conhecimento/fatos_fixos.csv"
PASTA = "data/processed/5_inducao"
PASTA_DIVISOES = "data/processed/5_inducao/por_divisao"
REPETICOES = list(range(10))
# predicados de cada condicao, com a aridade -- os mesmos em todas as divisoes, tenham fatos ou nao
ATENCAO = {"rel_alta": 2, "rel_media": 2, "rel_baixa": 2, "conteudo": 1, "contorno": 1, "vizinhanca": 1}
ESPECIALISTA = {"suspeita_alta": 1, "suspeita_moderada": 1, "suspeita_baixa": 1}
CONDICOES = {"atencao": ATENCAO, "especialista": ESPECIALISTA, "completo": {**ATENCAO, **ESPECIALISTA}}
AUXILIARES = ["aux"]
SEMENTES = [42, 43, 44, 45, 46]
PASSOS = 500
PASSOS_INFERENCIA = 3
VARIAVEIS_AUX = 0
TAXA = 0.05

tf.compat.v1.enable_eager_execution()
os.makedirs(PASTA_DIVISOES, exist_ok=True)
grupos = pd.read_csv(GRUPOS)
fatos_fixos = pd.read_csv(FATOS_FIXOS)
x0, x1 = Term(True, "X_0"), Term(True, "X_1")
print("Grupos:", len(grupos), "| condicoes:", list(CONDICOES), "| sementes:", SEMENTES)

for repeticao in REPETICOES:
    for condicao, predicados in CONDICOES.items():
        caminho_regras = os.path.join(PASTA_DIVISOES, str(repeticao) + "_" + condicao + "_regras.csv")
        caminho_grupos = os.path.join(PASTA_DIVISOES, str(repeticao) + "_" + condicao + "_grupos.csv")
        caminho_perdas = os.path.join(PASTA_DIVISOES, str(repeticao) + "_" + condicao + "_perdas.csv")
        if os.path.exists(caminho_regras):
            print("Ja feita: divisao", repeticao, condicao)
            continue
        dados = grupos[(grupos["repeticao"] == repeticao) & (grupos["condicao"] == condicao)].reset_index(drop=True)

        # ---------- fatos de fundo: os do grupo (texto do c2, G no lugar do grupo) e os fixos ----------
        fundo = []
        constantes = set(dados["grupo"])
        for _, row in dados.iterrows():
            for fato in row["fatos"].split(";"):
                if fato == "":
                    continue
                nome, argumentos = fato[:-1].split("(")
                termos = [row["grupo"] if a == "G" else a for a in argumentos.split(",")]
                constantes.update(termos)
                fundo.append(Atom([Term(False, a) for a in termos], nome))
        for _, row in fatos_fixos.iterrows():
            if row["predicado"] in predicados:
                constantes.add(row["arg1"])
                fundo.append(Atom([Term(False, row["arg1"])], row["predicado"]))

        # ---------- exemplos: maligno(G) com rotulo fracionario e peso, so nos grupos com validacao ----------
        rotulos = {}
        positivos, negativos = [], []
        for _, row in dados[dados["peso_validacao"] > 0].iterrows():
            atomo = Atom([Term(False, row["grupo"])], "maligno")
            rotulos[atomo] = (row["alvo_validacao"], row["peso_validacao"])
            (positivos if row["alvo_validacao"] >= 0.5 else negativos).append(atomo)

        # ---------- vocabulario e template (padrao do DILP-Core) ----------
        extensionais = [Atom([x0, x1][:aridade], nome) for nome, aridade in predicados.items()]
        alvo = Atom([x0], "maligno")
        auxiliares = [Atom([x0, x1], nome) for nome in AUXILIARES]
        regras_template = {alvo: (Rule_Template(0, False), Rule_Template(1, True))}
        for i, auxiliar in enumerate(auxiliares):
            # o primeiro auxiliar so usa o mundo; os seguintes podem usar os auxiliares anteriores
            regras_template[auxiliar] = (Rule_Template(VARIAVEIS_AUX, i > 0), None)
        vocabulario = Language_Frame(alvo, extensionais, constantes)
        template = Program_Template(auxiliares, regras_template, PASSOS_INFERENCIA)
        print("===== divisao", repeticao, condicao, "| constantes", len(constantes), "| fatos", len(fundo), "| exemplos", len(rotulos))

        # ---------- treino: uma rodada por semente, fica a de menor perda ----------
        melhor = None
        linhas_perdas = []
        for semente in SEMENTES:
            inicio = time.time()
            tf.random.set_seed(semente)
            np.random.seed(semente)
            with contextlib.redirect_stdout(io.StringIO()):
                dilp = DILP(vocabulario, fundo, positivos, negativos, template, rotulos=rotulos)
                otimizador = tf.compat.v1.train.RMSPropOptimizer(learning_rate=TAXA)
                variaveis = list(dilp.rule_weights.values())
                for passo in range(PASSOS):
                    otimizador.apply_gradients(zip(dilp.grad(), variaveis))
                    if (passo + 1) % 50 == 0:
                        linhas_perdas.append({"repeticao": repeticao, "condicao": condicao, "semente": semente, "passo": passo + 1, "perda": float(dilp.loss().numpy())})
                perda = float(dilp.loss().numpy())
            print("semente", semente, "| perda", round(perda, 4), "|", round(time.time() - inicio, 1), "s")
            if melhor is None or perda < melhor["perda"]:
                melhor = {"semente": semente, "perda": perda, "dilp": dilp}

        # ---------- regra: o par de clausulas de maior peso em cada predicado ----------
        dilp = melhor["dilp"]
        linhas_regras = []
        for predicado, pesos in dilp.rule_weights.items():
            probabilidade = tf.reshape(tf.nn.softmax(tf.reshape(pesos, [-1])), pesos.shape).numpy()
            i, j = np.unravel_index(np.argmax(probabilidade), probabilidade.shape)
            clausulas = dilp.clause_map[predicado]
            linhas_regras.append({"repeticao": repeticao, "condicao": condicao, "semente": melhor["semente"], "perda": melhor["perda"],
                "predicado": predicado.predicate, "clausula_1": str(clausulas[0][i]), "clausula_2": "" if clausulas[1][j] is None else str(clausulas[1][j]),
                "peso": float(probabilidade[i, j])})
            # pesos 0/1: a deducao com os fatos 0/1 vira logica pura
            discreto = np.full(probabilidade.shape, -1e4, dtype=np.float32)
            discreto[i, j] = 1e4
            pesos.assign(discreto)
        with contextlib.redirect_stdout(io.StringIO()):
            valoracao = dilp.deduction().numpy()
        linhas_grupos = []
        for _, row in dados.iterrows():
            atomo = Atom([Term(False, row["grupo"])], "maligno")
            linhas_grupos.append({"repeticao": repeticao, "condicao": condicao, "grupo": row["grupo"], "fatos": row["fatos"],
                "peso_validacao": row["peso_validacao"], "alvo_validacao": row["alvo_validacao"],
                "maligno_regra": int(valoracao[dilp.valuation_mapping[atomo]] >= 0.5)})
        pd.DataFrame(linhas_grupos).to_csv(caminho_grupos, index=False)
        pd.DataFrame(linhas_perdas).to_csv(caminho_perdas, index=False)
        pd.DataFrame(linhas_regras).to_csv(caminho_regras, index=False)
        for linha in linhas_regras:
            print(linha["predicado"], "<-", linha["clausula_1"], "|", linha["clausula_2"], "| peso", round(linha["peso"], 3))

# ---------- juntar ----------
arquivos = [(r, c) for r in REPETICOES for c in CONDICOES if os.path.exists(os.path.join(PASTA_DIVISOES, str(r) + "_" + c + "_regras.csv"))]
regras = pd.concat([pd.read_csv(os.path.join(PASTA_DIVISOES, str(r) + "_" + c + "_regras.csv"), keep_default_na=False) for r, c in arquivos], ignore_index=True)
previsoes = pd.concat([pd.read_csv(os.path.join(PASTA_DIVISOES, str(r) + "_" + c + "_grupos.csv")) for r, c in arquivos], ignore_index=True)
regras.to_csv(os.path.join(PASTA, "regras.csv"), index=False)
previsoes.to_csv(os.path.join(PASTA, "previsoes_grupos.csv"), index=False)
perdas = pd.concat([pd.read_csv(os.path.join(PASTA_DIVISOES, str(r) + "_" + c + "_perdas.csv")) for r, c in arquivos], ignore_index=True)
perdas.to_csv(os.path.join(PASTA, "perdas.csv"), index=False)
print("Regra de maligno mais frequente por condicao:")
print(regras[regras["predicado"] == "maligno"].groupby("condicao")[["clausula_1", "clausula_2"]].agg(lambda s: s.value_counts().index[0]).to_string())
print("Regras induzidas para", len(arquivos), "pares de divisao e condicao.")
print("Salvo em:", PASTA)
