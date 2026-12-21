# Etapa 4 do pipeline, parte 1: tabela de leitura das regras -- o que cada regiao do mundo significa
# clinicamente: as caracteristicas do ACR avaliadas nela e a relevancia clinica (thyroid_clean, Xi, Wang e
# Yang, 2022). Fica fora do mundo do dILP: um fato fixo por regiao seria so outro nome para a mesma regiao
# (11/11/2026); a tabela serve para traduzir as regras induzidas em frases clinicas.
#
#   medida      razao de risco (RR) = % de malignos com o achado / % de malignos sem ele, com IC de 95% por
#               bootstrap por paciente (coluna id) -- o mesmo paciente tem varios nodulos, entao a reamostragem
#               sorteia pacientes, nao nodulos
#   regiao      cada achado e avaliado numa regiao (ACR TI-RADS, Tessler et al., 2017); a regiao recebe o maior
#               RR dos seus achados -- todos os RR ficam acima de 1, entao um fato so (clin_alta) nao separaria
#               nada; o nivel vem da ordem: maior RR = alta, depois media, depois baixa (mesma escala do SHAP)
#   codigos     conferidos contra a Tabela 1 do artigo: composition 2 = solido; echo_strength 4 = hipoecoico;
#               calcification 1 = presente; shape 1 = contorno irregular; margin 1 = nao nitida;
#               echo_pattern 1 = glandula heterogenea; blood_flow fica fora (Doppler, nao aparece no modo B)
#
# Roda sem GPU. Saidas em data/processed/4_conhecimento/: relevancia_clinica.csv (uma linha por achado, com
# a regiao e o nivel da regiao) e tabela_leitura.csv (uma linha por regiao).

import os
import numpy as np
import pandas as pd

ENTRADA = "data/raw/thyroid_clean/thyroid_clean.csv"
SAIDA = "data/processed/4_conhecimento/relevancia_clinica.csv"
SAIDA_LEITURA = "data/processed/4_conhecimento/tabela_leitura.csv"
REAMOSTRAGENS = 2000
SEMENTE = 0
# achado -> (coluna, valor que indica o achado, regioes onde e avaliado)
ACHADOS = {
    "calcificacao_presente": ("calcification", 1, ["interior"]),
    "contorno_irregular": ("shape", 1, ["borda"]),
    "composicao_solida": ("composition", 2, ["interior"]),
    "margem_nao_nitida": ("margin", 1, ["borda"]),
    "hipoecoico": ("echo_strength", 4, ["interior", "entorno"]),
    "glandula_heterogenea": ("echo_pattern", 1, ["entorno"]),
}
REGIOES = ["interior", "borda", "entorno"]
NIVEIS = ["alta", "media", "baixa"]
# regiao -> (predicado do mundo, caracteristicas do ACR avaliadas nela -- white paper, Tessler et al., 2017)
LEITURA = {
    "interior": ("conteudo", "composicao, ecogenicidade e focos ecogenicos"),
    "borda": ("contorno", "forma e margem; foco periferico"),
    "entorno": ("vizinhanca", "extensao extratireoidiana; referencia da ecogenicidade"),
}

os.makedirs(os.path.dirname(SAIDA), exist_ok=True)
dados = pd.read_csv(ENTRADA)
print("thyroid_clean:", len(dados), "nodulos de", dados["id"].nunique(), "pacientes;", round(dados["mal"].mean() * 100, 1), "% malignos")

# linhas de cada paciente, para o bootstrap sortear pacientes inteiros
pacientes = dados["id"].unique()
linhas_do_paciente = dados.groupby("id").indices
rng = np.random.default_rng(SEMENTE)
sorteios = []
for _ in range(REAMOSTRAGENS):
    escolhidos = rng.choice(pacientes, size=len(pacientes), replace=True)
    sorteios.append(np.concatenate([linhas_do_paciente[p] for p in escolhidos]))

malignos = dados["mal"].to_numpy()
linhas = []
for achado, (coluna, valor, regioes) in ACHADOS.items():
    com = (dados[coluna] == valor).to_numpy()
    rr = malignos[com].mean() / malignos[~com].mean()
    rr_boot = []
    for indices in sorteios:
        com_b = com[indices]
        mal_b = malignos[indices]
        # sem nodulo com ou sem o achado no sorteio a RR nao existe -- o sorteio e ignorado
        if com_b.sum() == 0 or (~com_b).sum() == 0 or mal_b[~com_b].mean() == 0:
            continue
        rr_boot.append(mal_b[com_b].mean() / mal_b[~com_b].mean())
    for regiao in regioes:
        linhas.append({"achado": achado, "coluna": coluna, "regiao": regiao, "n_com_achado": int(com.sum()),
            "rr": rr, "ic_inferior": np.percentile(rr_boot, 2.5), "ic_superior": np.percentile(rr_boot, 97.5)})
resultado = pd.DataFrame(linhas)

# nivel da regiao: ordem pelo maior RR dos seus achados
maior_rr = resultado.groupby("regiao")["rr"].max().reindex(REGIOES)
ordem = maior_rr.sort_values(ascending=False).index.tolist()
nivel_da_regiao = {regiao: NIVEIS[i] for i, regiao in enumerate(ordem)}
resultado["rr_maior_da_regiao"] = resultado["regiao"].map(maior_rr)
resultado["nivel_regiao"] = resultado["regiao"].map(nivel_da_regiao)
resultado.to_csv(SAIDA, index=False)

print("RR por achado (IC 95% por bootstrap de pacientes):")
print(resultado[["achado", "regiao", "rr", "ic_inferior", "ic_superior"]].round(2).to_string(index=False))
# tabela de leitura: uma linha por regiao, com o achado de maior RR
linhas_leitura = []
for regiao in REGIOES:
    maior = resultado[resultado["regiao"] == regiao].sort_values("rr", ascending=False).iloc[0]
    linhas_leitura.append({"regiao": regiao, "predicado": LEITURA[regiao][0], "caracteristicas_acr": LEITURA[regiao][1],
        "relevancia_clinica": nivel_da_regiao[regiao], "achado_maior_rr": maior["achado"], "rr": maior["rr"],
        "ic_inferior": maior["ic_inferior"], "ic_superior": maior["ic_superior"]})
leitura = pd.DataFrame(linhas_leitura)
leitura.to_csv(SAIDA_LEITURA, index=False)
print("Nivel de cada regiao:", nivel_da_regiao)
print("Tabela de leitura:")
print(leitura.round(2).to_string(index=False))
print("Relevancia calculada para", len(ACHADOS), "achados e", len(REGIOES), "regioes.")
print("Salvo em:", SAIDA)
print("Salvo em:", SAIDA_LEITURA)
