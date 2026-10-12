# Etapa 2 do pipeline: investigacao do brilho no ThyroidXL (decisao de 02/10).
#
# Pergunta: na etapa 1, o brilho medio da imagem (AUC 0,39) e a fracao de pixels quase
# brancos (AUC 0,41) separaram um pouco benigno de maligno. Isso vem do NODULO (diferenca
# real, ex.: malignos mais hipoecoicos) ou da AQUISICAO (ganho do aparelho diferente por
# classe)? Se vier da aquisicao, o modelo pode aprender um atalho que nao existe nas outras
# bases.
#
# Como: o brilho e medido em tres regioes de cada imagem (ja em cinza, script p1):
#   nodulo   dentro da bbox anotada
#   tecido   fora da bbox, abaixo da faixa da pele -- o que nao e o nodulo
#   pele     faixa de cima da imagem (FAIXA_PELE da altura), campo proximo do transdutor;
#            depende so do ganho e da pessoa, nao do nodulo
# Leitura: AUC perto de 0,5 no tecido e na pele e longe de 0,5 no nodulo = diferenca real.
# AUC longe de 0,5 tambem no tecido e na pele = aquisicao (atalho possivel).
# Tambem o contraste nodulo/tecido, que e o que a ecogenicidade do ACR mede.
#
# Media por paciente (as imagens do mesmo paciente nao sao independentes).
# Saida: data/interim/2_preprocessamento/thyroidxl_brilho.csv e o resumo das AUCs.

import numpy as np
import pandas as pd
from PIL import Image

ENTRADA = "data/interim/2_preprocessamento/thyroidxl.csv"
SAIDA = "data/interim/2_preprocessamento/thyroidxl_brilho.csv"
FAIXA_PELE = 0.1
PERCENTIL_SATURADO = 250

base = pd.read_csv(ENTRADA).dropna(subset=["xmin"])
linhas = []
for _, row in base.iterrows():
    cinza = np.array(Image.open(row["imagem"])).astype(float)
    altura = cinza.shape[0]
    dentro = np.zeros(cinza.shape, dtype=bool)
    dentro[int(row["ymin"]):int(row["ymax"]) + 1, int(row["xmin"]):int(row["xmax"]) + 1] = True
    pele = np.zeros(cinza.shape, dtype=bool)
    pele[:int(FAIXA_PELE * altura), :] = True
    tecido = ~dentro & ~pele
    linhas.append({
        "id_nodulo": row["id_nodulo"],
        "mal": row["mal"],
        "tamanho_imagem": str(cinza.shape[1]) + "x" + str(altura),
        "brilho_imagem": cinza.mean(),
        "brilho_nodulo": cinza[dentro].mean(),
        "brilho_tecido": cinza[tecido].mean(),
        "brilho_pele": cinza[pele].mean(),
        "contraste_nodulo_tecido": cinza[dentro].mean() / max(cinza[tecido].mean(), 1.0),
        "saturados_nodulo": float((cinza[dentro] >= PERCENTIL_SATURADO).mean()),
        "saturados_tecido": float((cinza[tecido] >= PERCENTIL_SATURADO).mean()),
    })
    if len(linhas) % 2000 == 0:
        print(len(linhas), "de", len(base), "imagens medidas")
medidas = pd.DataFrame(linhas)
medidas.to_csv(SAIDA, index=False)

# AUC por paciente (soma de postos); 0,5 = nao separa
por_paciente = medidas.groupby("id_nodulo").mean(numeric_only=True)
resumo = []
for coluna in ["brilho_imagem", "brilho_nodulo", "brilho_tecido", "brilho_pele", "contraste_nodulo_tecido", "saturados_nodulo", "saturados_tecido"]:
    postos = por_paciente[coluna].rank()
    n1 = int(por_paciente["mal"].sum())
    n0 = len(por_paciente) - n1
    auc = (postos[por_paciente["mal"] == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    resumo.append({"medida": coluna, "auc_malignidade": round(auc, 3), "mediana_benigno": round(por_paciente.loc[por_paciente["mal"] == 0, coluna].median(), 3), "mediana_maligno": round(por_paciente.loc[por_paciente["mal"] == 1, coluna].median(), 3)})
resumo = pd.DataFrame(resumo)
print(resumo.to_string(index=False))
print("Tamanho de imagem x malignidade (imagens):")
print(pd.crosstab(medidas["tamanho_imagem"], medidas["mal"]).head(10))
print("Leitura: AUC longe de 0,5 em brilho_pele e brilho_tecido indica diferenca de aquisicao (atalho);")
print("longe de 0,5 so em brilho_nodulo e contraste indica diferenca real do nodulo.")
print("Medidas calculadas para", len(medidas), "imagens de", len(por_paciente), "pacientes.")
print("Salvo em:", SAIDA)
