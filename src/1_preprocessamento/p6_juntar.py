# Etapa 1 (pre-processamento): junta ThyroidXL, TN5000 e TN3K numa tabela unica, com as mesmas colunas.
#
# Saida: data/interim/2_preprocessamento/imagens.csv (uma linha por imagem).

import os
import pandas as pd

PASTA = "data/interim/2_preprocessamento"
BASES = ["thyroidxl", "tn5000", "tn3k"]
COLUNAS = ["fonte", "id_imagem", "id_nodulo", "grupo", "imagem", "mal", "tirads_informado", "xmin", "ymin", "xmax", "ymax"]

juntas = pd.concat([pd.read_csv(os.path.join(PASTA, base + ".csv"))[COLUNAS] for base in BASES], ignore_index=True)
juntas.to_csv(os.path.join(PASTA, "imagens.csv"), index=False)

print(juntas.groupby("fonte").agg(imagens=("id_imagem", "size"), nodulos=("id_nodulo", "nunique"), malignos=("mal", "sum")))
print("Sem rotulo:", int(juntas["mal"].isna().sum()), "| sem bbox:", int(juntas["xmin"].isna().sum()), "| id_imagem repetido:", int(juntas["id_imagem"].duplicated().sum()))
print("Salvo em:", os.path.join(PASTA, "imagens.csv"))
