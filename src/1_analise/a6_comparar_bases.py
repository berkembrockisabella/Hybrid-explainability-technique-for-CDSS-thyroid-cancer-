# Etapa 3 do protocolo (secoes 3.2 e 3.4): compara as bases candidatas ao extrator (STN,
# Stanford, DDTI) entre si e com a base final (ThyroidXL, TN5000), por nodulo, para
# decidir o papel de cada candidata. Nada e tratado aqui, so medido.
#   1. DDTI: casos com um unico contorno e laudo completo (o unico subconjunto em que o
#      laudo se liga a um nodulo), com os descritores convertidos para as classes ACR
#   2. distribuicao das classes ACR por base (cinco caracteristicas e tipos de foco)
#   3. consistencia do rotulo: soma dos pontos ACR contra o nivel TR informado
#   4. nivel TR e tamanho contra a base final
#
# Entradas: data/interim/2_preprocessamento/imagens.csv (formato comum) e, para a DDTI,
# data/interim/1_analise/ddti/inventario.csv e contornos.csv (a DDTI nao entrou na etapa 4).
# Saidas em data/interim/1_analise/comparacao/: distribuicao_classes.csv, resumo_bases.csv,
# tr_e_tamanho.csv e ddti_um_contorno.csv.

import os
import numpy as np
import pandas as pd

ENTRADA = "data/interim/2_preprocessamento/imagens.csv"
DDTI_INVENTARIO = "data/interim/1_analise/ddti/inventario.csv"
DDTI_CONTORNOS = "data/interim/1_analise/ddti/contornos.csv"
SAIDA = "data/interim/1_analise/comparacao"
CARACTERISTICAS = ["composition", "echogenicity", "shape", "margin", "foci_presenca", "foci_macro", "foci_rim", "foci_punctate"]
# de onde vem o rotulo de cada base (artigos e auditoria da etapa 3.1)
ORIGEM_ROTULO = {"stn": "por imagem (descritores ACR anotados)", "stanford": "laudo estruturado, por nodulo (aplicado aos quadros do cine)", "ddti": "laudo por caso (escala TI-RADS antiga, nao ACR)"}

# conversao dos descritores da DDTI para as classes ACR (Tessler et al., 2017) -- 'dense'
# nao tem correspondente claro no ACR e fica ausente; a DDTI nao traz forma
MAPA_COMPOSICAO = {"cystic": 0, "spongiform": 0, "predominantly cystic": 1, "predominantly solid": 1, "solid": 2}
MAPA_ECOGENICIDADE = {"hyperechogenicity": 1, "isoechogenicity": 1, "hypoechogenicity": 2, "marked hypoechogenicity": 3}
MAPA_MARGEM = {"well defined": 0, "well defined smooth": 0, "ill defined": 0, "ill- defined": 0, "microlobulated": 2, "macrolobulated": 2, "spiculated": 2}
MAPA_CALCIFICACAO = {"non": "nenhum", "microcalcifications": "puntiforme", "microcalcification": "puntiforme", "macrocalcifications": "macro", "macrocalcification": "macro"}

os.makedirs(SAIDA, exist_ok=True)

# ---------- 1. DDTI: casos com um unico contorno e laudo completo ----------
inventario = pd.read_csv(DDTI_INVENTARIO)
contornos = pd.read_csv(DDTI_CONTORNOS)
contornos_por_caso = contornos.groupby("caso").agg(contornos=("regiao", "size"), imagens=("imagem", "nunique"), max_regioes=("n_regioes_na_imagem", "max"))
casos = inventario.drop_duplicates("caso").set_index("caso").join(contornos_por_caso)
# um contorno por imagem (o caso pode ter mais de uma imagem do mesmo nodulo)
casos["um_contorno"] = casos["max_regioes"] == 1
casos["laudo_completo"] = casos[["composition", "echogenicity", "margins", "calcifications"]].notna().all(axis=1)
print("DDTI:", len(casos), "casos |", int(casos["um_contorno"].sum()), "com um contorno por imagem |", int(casos["laudo_completo"].sum()), "com laudo completo |", int((casos["um_contorno"] & casos["laudo_completo"]).sum()), "com os dois")

linhas = []
for caso, row in casos[casos["um_contorno"] & casos["laudo_completo"]].iterrows():
    calcificacao = MAPA_CALCIFICACAO.get(row["calcifications"])
    linhas.append({
        "fonte": "ddti", "id_nodulo": "ddti_" + str(caso), "grupo": "ddti_" + str(caso),
        "composition": MAPA_COMPOSICAO.get(row["composition"], np.nan),
        "echogenicity": MAPA_ECOGENICIDADE.get(row["echogenicity"], np.nan),
        "shape": np.nan,
        "margin": MAPA_MARGEM.get(row["margins"], np.nan),
        "foci_presenca": np.nan if calcificacao is None else float(calcificacao != "nenhum"),
        "foci_macro": np.nan if calcificacao is None else float(calcificacao == "macro"),
        # a DDTI nao tem a categoria periferica: so 'nenhum' permite afirmar que nao ha
        "foci_rim": 0.0 if calcificacao == "nenhum" else np.nan,
        "foci_punctate": np.nan if calcificacao is None else float(calcificacao == "puntiforme"),
        "tirads_informado": np.nan, "size_mm": np.nan, "imagens": row["imagens"],
    })
ddti = pd.DataFrame(linhas)
ddti.to_csv(os.path.join(SAIDA, "ddti_um_contorno.csv"), index=False)

# ---------- bases do formato comum, por nodulo ----------
dados = pd.read_csv(ENTRADA, low_memory=False)
imagens_por_nodulo = dados.groupby("id_nodulo").size().rename("imagens")
nodulos = dados.drop_duplicates("id_nodulo").set_index("id_nodulo").join(imagens_por_nodulo).reset_index()
nodulos["foci_presenca"] = np.where(nodulos["echogenic_foci"].isna(), np.nan, (nodulos["echogenic_foci"] > 0).astype(float))
nodulos = pd.concat([nodulos, ddti], ignore_index=True)

# ---------- 2. distribuicao das classes ACR por base ----------
linhas = []
for fonte in ["stn", "stanford", "ddti"]:
    parte = nodulos[nodulos["fonte"] == fonte]
    for caracteristica in CARACTERISTICAS:
        valores = parte[caracteristica].dropna()
        for classe, n in valores.value_counts().sort_index().items():
            linhas.append({"fonte": fonte, "caracteristica": caracteristica, "classe": int(classe), "nodulos": int(n), "fracao": n / len(valores), "com_rotulo": len(valores)})
distribuicao = pd.DataFrame(linhas)
distribuicao.to_csv(os.path.join(SAIDA, "distribuicao_classes.csv"), index=False)

# ---------- 3. consistencia: soma dos pontos ACR contra o nivel TR informado ----------
# so STN e Stanford (a DDTI usa outra escala de TI-RADS); echogenic_foci ja e a soma dos
# pontos de focos
pontos = nodulos[["composition", "echogenicity", "shape", "margin", "echogenic_foci"]].sum(axis=1, min_count=5)
nodulos["tr_pela_soma"] = np.select([pontos <= 1, pontos == 2, pontos == 3, pontos <= 6, pontos >= 7], [1, 2, 3, 4, 5], default=np.nan)
nodulos.loc[pontos.isna(), "tr_pela_soma"] = np.nan

linhas = []
for fonte in ["stn", "stanford", "ddti", "thyroidxl", "tn5000"]:
    parte = nodulos[nodulos["fonte"] == fonte]
    comparaveis = parte["tr_pela_soma"].notna() & parte["tirads_informado"].notna()
    linhas.append({
        "fonte": fonte, "nodulos": len(parte), "grupos": parte["grupo"].nunique(), "imagens": int(parte["imagens"].sum()),
        "origem_rotulo": ORIGEM_ROTULO.get(fonte, "sem rotulo ACR (base final)"),
        "concordancia_soma_tr": (parte.loc[comparaveis, "tr_pela_soma"] == parte.loc[comparaveis, "tirads_informado"]).mean() if comparaveis.any() else np.nan,
        "nodulos_comparados": int(comparaveis.sum()),
    })
resumo = pd.DataFrame(linhas)
resumo.to_csv(os.path.join(SAIDA, "resumo_bases.csv"), index=False)

# ---------- 4. nivel TR e tamanho contra a base final ----------
linhas = []
for fonte in ["stn", "stanford", "thyroidxl"]:
    parte = nodulos[nodulos["fonte"] == fonte]
    for nivel, n in parte["tirads_informado"].value_counts(normalize=True).sort_index().items():
        linhas.append({"fonte": fonte, "medida": "TR" + str(int(nivel)), "valor": n})
    if parte["size_mm"].notna().any():
        for nome, valor in parte["size_mm"].describe()[["mean", "25%", "50%", "75%"]].items():
            linhas.append({"fonte": fonte, "medida": "tamanho_mm_" + nome, "valor": valor})
tr_tamanho = pd.DataFrame(linhas)
tr_tamanho.to_csv(os.path.join(SAIDA, "tr_e_tamanho.csv"), index=False)

pd.set_option("display.width", 200)
print(resumo)
print(distribuicao.pivot_table(index=["caracteristica", "classe"], columns="fonte", values="nodulos", aggfunc="first").fillna(0).astype(int))
print(tr_tamanho.pivot_table(index="medida", columns="fonte", values="valor", aggfunc="first").round(2))
print("Comparacao calculada para", len(nodulos), "nodulos de", nodulos["fonte"].nunique(), "bases.")
print("Salvo em:", SAIDA)
