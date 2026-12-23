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
#   sementes     SEMENTES inicializacoes -- com um sorteio so, uma regra ruim por minimo local pareceria defeito
#                do mundo
#   regra        duas extracoes, sempre aplicadas como logica pura (pesos 0/1) aos fatos de todos os grupos,
#                inclusive os so do teste -- a previsao do grupo vale para os seus nodulos:
#                  discreta     (principal, 21/12/2026) os CANDIDATOS programas mais provaveis de cada semente sao
#                               testados ja como logica pura, e fica o de maior fidelidade balanceada a rede na
#                               validacao; empate -> o mais provavel. Motivo: a perda premia a mistura de clausulas,
#                               e pegar so a de maior peso descartava a mistura sem conferir a regra que sobrava
#                  maior_peso   (ablacao, a regra ate 15/12/2026) semente de menor perda e, em cada predicado, o par
#                               de clausulas de maior peso
#                Balanceada (media dos acertos nos malignos e nos benignos da rede) -- a rede chama de maligno so
#                cerca de 35% dos nodulos, e a fidelidade simples favorece a regra que quase sempre diz benigno
#
# O DILP-Core imprime muito a cada passo; a saida dele e descartada (so os prints deste script aparecem).
# Roda sem GPU (TensorFlow). Retoma de onde parou. Antes: c2_mundo.py. Saidas em data/processed/5_inducao_discreta/
# (os resultados de 15/12/2026 continuam em data/processed/5_inducao/):
#   por_divisao/<repeticao>_<condicao>_regras.csv, _grupos.csv e _perdas.csv; regras.csv, previsoes_grupos.csv e perdas.csv
# regras e previsoes tem uma linha por extracao (coluna extracao).

import os
import io
import sys
import time
import itertools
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
PASTA = "data/processed/5_inducao_discreta"
PASTA_DIVISOES = "data/processed/5_inducao_discreta/por_divisao"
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
# programas testados por semente na extracao discreta -- o mesmo valor do piloto de 21/12/2026
CANDIDATOS = 100

# a ordem das clausulas no DILP-Core sai de conjuntos de textos, que o Python embaralha a cada execucao -- sem fixar
# isso, a mesma semente cai em clausulas diferentes e a rodada nao se repete
if os.environ.get("PYTHONHASHSEED") != "0":
    raise SystemExit("Defina PYTHONHASHSEED=0 antes de rodar (PowerShell: $env:PYTHONHASHSEED=0 | cmd: set PYTHONHASHSEED=0)")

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

        # ---------- validacao: decisao da rede em cada grupo, para a fidelidade da extracao discreta ----------
        peso_maligno = (dados["alvo_validacao"] * dados["peso_validacao"]).values
        peso_benigno = ((1 - dados["alvo_validacao"]) * dados["peso_validacao"]).values

        # ---------- treino: uma rodada por semente; guarda a melhor de cada extracao ----------
        melhor = None
        melhor_discreta = None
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
            # extracao maior_peso: semente de menor perda, par de clausulas de maior peso em cada predicado
            probabilidades = {p: tf.reshape(tf.nn.softmax(tf.reshape(pesos, [-1])), pesos.shape).numpy() for p, pesos in dilp.rule_weights.items()}
            if melhor is None or perda < melhor["perda"]:
                programa = {p: np.unravel_index(np.argmax(prob), prob.shape) for p, prob in probabilidades.items()}
                melhor = {"semente": semente, "perda": perda, "dilp": dilp, "programa": programa, "probabilidades": probabilidades, "fidelidade_validacao": np.nan}

            # extracao discreta: programa = um par de clausulas por predicado; os mais provaveis pelo produto dos pesos
            opcoes = []
            for p, prob in probabilidades.items():
                maiores = np.argsort(-prob, axis=None)[:2 * CANDIDATOS]
                opcoes.append([(p, np.unravel_index(m, prob.shape), prob.flat[m]) for m in maiores])
            programas = sorted(itertools.product(*opcoes), key=lambda programa: -np.prod([o[2] for o in programa]))[:CANDIDATOS]
            fatos_mundo = np.asarray(dilp.base_valuation).reshape(-1)
            posicoes = [dilp.valuation_mapping[Atom([Term(False, g)], "maligno")] for g in dados["grupo"]]
            for opcao in programas:
                # deducao logica do programa sobre os fatos, com os mesmos passos de encadeamento do treino
                verdade = fatos_mundo.copy()
                for _ in range(PASSOS_INFERENCIA):
                    nova = verdade.copy()
                    for p, par, _ in opcao:
                        for lado in [0, 1]:
                            if dilp.clause_map[p][lado][par[lado]] is None:
                                continue
                            corpo = np.asarray(dilp.deduction_map[p][0][lado][par[lado]])
                            nova = np.maximum(nova, (verdade[corpo[:, :, 0]] * verdade[corpo[:, :, 1]]).max(axis=1))
                    verdade = nova
                previsao = verdade[posicoes] >= 0.5
                acerto_maligno = (peso_maligno * previsao).sum() / max(peso_maligno.sum(), 1e-12)
                acerto_benigno = (peso_benigno * ~previsao).sum() / max(peso_benigno.sum(), 1e-12)
                # arredonda para o empate nao ser decidido por erro de ponto flutuante
                fidelidade = round(float((acerto_maligno + acerto_benigno) / 2), 6)
                chance = float(np.prod([o[2] for o in opcao]))
                if melhor_discreta is None or (fidelidade, chance) > (melhor_discreta["fidelidade_validacao"], melhor_discreta["chance"]):
                    melhor_discreta = {"semente": semente, "perda": perda, "dilp": dilp, "programa": {p: par for p, par, _ in opcao}, "probabilidades": probabilidades,
                        "fidelidade_validacao": fidelidade, "chance": chance}
            print("semente", semente, "| perda", round(perda, 4), "| melhor fidelidade balanceada ate aqui", round(melhor_discreta["fidelidade_validacao"], 3), "|", round(time.time() - inicio, 1), "s")

        # ---------- regra de cada extracao, aplicada a todos os grupos ----------
        linhas_regras = []
        linhas_grupos = []
        for extracao, escolhido in [("discreta", melhor_discreta), ("maior_peso", melhor)]:
            dilp = escolhido["dilp"]
            for predicado, pesos in dilp.rule_weights.items():
                i, j = escolhido["programa"][predicado]
                clausulas = dilp.clause_map[predicado]
                linhas_regras.append({"repeticao": repeticao, "condicao": condicao, "extracao": extracao, "semente": escolhido["semente"], "perda": escolhido["perda"],
                    "fidelidade_validacao": escolhido["fidelidade_validacao"], "predicado": predicado.predicate, "clausula_1": str(clausulas[0][i]),
                    "clausula_2": "" if clausulas[1][j] is None else str(clausulas[1][j]), "peso": float(escolhido["probabilidades"][predicado][i, j])})
                # pesos 0/1: a deducao com os fatos 0/1 vira logica pura
                discreto = np.full(pesos.shape, -1e4, dtype=np.float32)
                discreto[i, j] = 1e4
                pesos.assign(discreto)
            with contextlib.redirect_stdout(io.StringIO()):
                valoracao = dilp.deduction().numpy()
            for _, row in dados.iterrows():
                atomo = Atom([Term(False, row["grupo"])], "maligno")
                linhas_grupos.append({"repeticao": repeticao, "condicao": condicao, "extracao": extracao, "grupo": row["grupo"], "fatos": row["fatos"],
                    "peso_validacao": row["peso_validacao"], "alvo_validacao": row["alvo_validacao"],
                    "maligno_regra": int(valoracao[dilp.valuation_mapping[atomo]] >= 0.5)})
        pd.DataFrame(linhas_grupos).to_csv(caminho_grupos, index=False)
        pd.DataFrame(linhas_perdas).to_csv(caminho_perdas, index=False)
        pd.DataFrame(linhas_regras).to_csv(caminho_regras, index=False)
        for linha in linhas_regras:
            print(linha["extracao"], "|", linha["predicado"], "<-", linha["clausula_1"], "|", linha["clausula_2"], "| peso", round(linha["peso"], 3))

# ---------- juntar ----------
arquivos = [(r, c) for r in REPETICOES for c in CONDICOES if os.path.exists(os.path.join(PASTA_DIVISOES, str(r) + "_" + c + "_regras.csv"))]
regras = pd.concat([pd.read_csv(os.path.join(PASTA_DIVISOES, str(r) + "_" + c + "_regras.csv"), keep_default_na=False) for r, c in arquivos], ignore_index=True)
previsoes = pd.concat([pd.read_csv(os.path.join(PASTA_DIVISOES, str(r) + "_" + c + "_grupos.csv")) for r, c in arquivos], ignore_index=True)
regras.to_csv(os.path.join(PASTA, "regras.csv"), index=False)
previsoes.to_csv(os.path.join(PASTA, "previsoes_grupos.csv"), index=False)
perdas = pd.concat([pd.read_csv(os.path.join(PASTA_DIVISOES, str(r) + "_" + c + "_perdas.csv")) for r, c in arquivos], ignore_index=True)
perdas.to_csv(os.path.join(PASTA, "perdas.csv"), index=False)
print("Regra de maligno mais frequente por condicao e extracao:")
print(regras[regras["predicado"] == "maligno"].groupby(["condicao", "extracao"])[["clausula_1", "clausula_2"]].agg(lambda s: s.value_counts().index[0]).to_string())
print("Regras induzidas para", len(arquivos), "pares de divisao e condicao.")
print("Salvo em:", PASTA)
