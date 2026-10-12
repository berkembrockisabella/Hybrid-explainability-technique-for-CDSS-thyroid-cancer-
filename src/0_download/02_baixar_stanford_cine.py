# Baixa a base Stanford Thyroid Ultrasound Cine-clip (AIMI) pelo Redivis e grava em
# data/raw/stanford_cine.
#
# ATENCAO: rodar no Windows (terminal normal, na raiz do repositorio), nao no Claude --
# o Redivis esta bloqueado nos ambientes do Claude.
# Antes de rodar: pip install redivis h5py. Na primeira chamada o redivis abre o
# navegador para login (ou usa a variavel de ambiente REDIVIS_API_TOKEN).
#
# Rodar em duas etapas: primeiro com BAIXAR_HDF5 = False, so as tabelas de metadados
# (pequenas), para conferir se os descritores TI-RADS estao la; depois com True, para
# baixar o dataset.hdf5 (~36 GB).

import os
import redivis

PASTA_SAIDA = "data/raw/stanford_cine"
BAIXAR_HDF5 = False

# referencia da tabela de arquivos (copiada da aba Files do Redivis)
TABELA_ARQUIVOS = "aimi.thyroid_ultrasound_cine_clip:2n5z:v1_0.files:f7ah"
# referencias das tabelas de metadados -- copiar da aba Tables do Redivis (botao de
# codigo Python de cada tabela) e colar aqui; o nome e so para o arquivo de saida
TABELAS_METADADOS = {
    # "metadata": "aimi.thyroid_ultrasound_cine_clip:2n5z:v1_0.<nome_da_tabela>:<id>",
}

os.makedirs(PASTA_SAIDA, exist_ok=True)

for nome, referencia in TABELAS_METADADOS.items():
    tabela = redivis.table(referencia).to_pandas_dataframe()
    caminho = os.path.join(PASTA_SAIDA, nome + ".csv")
    tabela.to_csv(caminho, index=False)
    print(nome, "->", tabela.shape[0], "linhas,", tabela.shape[1], "colunas")
    print("Colunas:", list(tabela.columns))
    print("Salvo em:", caminho)

if BAIXAR_HDF5:
    arquivo = redivis.table(TABELA_ARQUIVOS).file("dataset.hdf5")
    arquivo.download(PASTA_SAIDA)
    print("Salvo em:", os.path.join(PASTA_SAIDA, "dataset.hdf5"))
else:
    print("HDF5 nao baixado (BAIXAR_HDF5 = False) -- conferir os metadados primeiro.")
