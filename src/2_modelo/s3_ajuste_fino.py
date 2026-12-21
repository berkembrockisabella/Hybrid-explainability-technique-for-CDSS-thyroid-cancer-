# Etapa 2 do pipeline, parte 1: o modelo explicado -- a caixa-preta que classifica a imagem do nodulo em
# benigno ou maligno. USFM com ajuste fino parcial e a MLP como cabeca. Motivo do ajuste fino (28/10/2026):
# com o USFM congelado (s1 + s2, hoje em src/_fora_do_pipeline/), a MLP empatou com a regressao logistica (0,839 x 0,840 de acuracia
# balanceada, p = 0,79) -- sobre o vetor congelado a decisao e quase linear, e a camada oculta nao
# acrescenta nada. Desenho aprovado em 28/10/2026.
#
#   rede         USFM com os 8 primeiros blocos congelados (padroes gerais de ultrassom) e os ultimos
#                N_BLOCOS_AJUSTADOS = 4 ajustados, mais o fc_norm; cabeca = MLP com uma camada oculta de
#                128 (a mais escolhida no congelado, 6 de 10 divisoes), em PyTorch para o erro voltar ate
#                o USFM. O modelo explicado passa a ser USFM parcialmente ajustado + MLP
#   receita      a do s2_rede.py do backup, que ja rodou nesta maquina: AdamW (decaimento 0,05), taxa
#                5e-5 nos blocos e 1e-3 na cabeca, cosseno, ate 30 epocas, lote 16, precisao mista,
#                aumentos leves (espelhamento, rotacao ate 10 graus, brilho e contraste 0,1)
#   divisoes     treino = TN5000 e TN3K inteiros + treino_rede do ThyroidXL (TN3K desde 18/11/2026), cada imagem um
#                exemplo; a perda na validacao decide a parada antecipada (paciencia 6)
#   corte        o que maximiza a acuracia balanceada nos nodulos da validacao (sem peso de classe)
#   nodulo       media dos logitos das suas imagens, como no s2 (o SHAP da etapa 3 explica o logito)
#   repeticao    uma semente por divisao (SEMENTE + repeticao)
#
# Piloto (28/10/2026): REPETICOES = [0] mede o tempo real e compara com a MLP congelada na divisao 0;
# depois, REPETICOES = list(range(10)). Retoma de onde parou: divisao com previsao gravada nao e refeita.
#
# Rodar no Windows com GPU. Antes: etapa 1 (m2_recortes.py e d1_divisoes.py). Saidas:
#   data/processed/2_modelo/ajuste_fino/<repeticao>_previsoes_mlp.csv  nodulos da validacao e do teste
#   data/processed/2_modelo/ajuste_fino/resultados_por_divisao.csv     desempenho no teste
#   models/2_modelo/ajuste_fino_<repeticao>.pt   so as partes ajustadas (blocos finais, fc_norm, cabeca),
#                                                em meia precisao; o resto vem de models/usfm

import os
import sys
import copy
import random
import time
from functools import partial
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torchvision.transforms.v2 as T
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score, roc_curve

IMAGENS = "data/interim/4_preparacao/imagens.csv"
DIVISOES = "data/processed/1_preprocessamento/divisoes.csv"
PASTA_SAIDA = "data/processed/2_modelo/ajuste_fino"
PASTA_MODELOS = "models/2_modelo"
USFM_PESOS = "models/usfm/USFM_latest.pth"
# piloto (divisao 0) rodado em 28/10/2026: 0,851 -> 0,883 de acuracia balanceada, 45 min; aprovadas as 10
REPETICOES = list(range(10))
SEMENTE = 42
N_BLOCOS = 12
N_BLOCOS_AJUSTADOS = 4
CAMADA_OCULTA = 128
TAXA_BACKBONE = 5e-5
TAXA_CABECA = 1e-3
LOTE = 16
LOTE_PREVISAO = 64
EPOCAS = 30
PACIENCIA = 6

dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
usar_amp = dispositivo == "cuda"
os.makedirs(PASTA_SAIDA, exist_ok=True)
os.makedirs(PASTA_MODELOS, exist_ok=True)
print("Dispositivo:", dispositivo)

# ---------- dados ----------
imagens = pd.read_csv(IMAGENS, low_memory=False)
imagens = imagens[["fonte", "id_imagem", "id_nodulo", "mal", "recorte"]].reset_index(drop=True)
divisoes = pd.read_csv(DIVISOES)
print("Recortes:", len(imagens), "imagens de", imagens["id_nodulo"].nunique(), "nodulos")

# ---------- pesos do USFM ----------
sys.path.append("third_party/USFM")
from usdsgen.modules.backbone.vision_transformer import VisionTransformer
pesos_usfm = torch.load(USFM_PESOS, map_location="cpu", weights_only=False)
for chave in ["model", "state_dict", "module"]:
    if isinstance(pesos_usfm, dict) and isinstance(pesos_usfm.get(chave), dict):
        pesos_usfm = pesos_usfm[chave]
limpos = {}
for chave, valor in pesos_usfm.items():
    for prefixo in ["module.", "encoder.", "backbone."]:
        if chave.startswith(prefixo):
            chave = chave[len(prefixo):]
    limpos[chave] = valor
if "rel_pos_bias.relative_position_bias_table" in limpos:
    compartilhado = limpos.pop("rel_pos_bias.relative_position_bias_table")
    for i in range(N_BLOCOS):
        limpos["blocks." + str(i) + ".attn.relative_position_bias_table"] = compartilhado.clone()
pesos_usfm = {chave: valor for chave, valor in limpos.items() if "relative_position_index" not in chave}
configuracao = {"input_size": (3, 224, 224), "interpolation": "bicubic", "mean": timm.data.IMAGENET_DEFAULT_MEAN, "std": timm.data.IMAGENET_DEFAULT_STD, "crop_pct": 1.0}
entrada_modelo = timm.data.create_transform(**configuracao)
aumento = T.Compose([T.RandomHorizontalFlip(), T.RandomRotation(10), T.ColorJitter(brightness=0.1, contrast=0.1)])
primeiro_ajustado = N_BLOCOS - N_BLOCOS_AJUSTADOS

for repeticao in REPETICOES:
    caminho_previsoes = os.path.join(PASTA_SAIDA, str(repeticao) + "_previsoes_mlp.csv")
    if os.path.exists(caminho_previsoes):
        print("Ja feita: divisao", repeticao)
        continue
    semente = SEMENTE + repeticao
    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)
    conjunto = divisoes[divisoes["repeticao"] == repeticao].set_index("id_nodulo")["conjunto"]
    imagens["conjunto"] = imagens["id_nodulo"].map(conjunto)
    # TN5000 e TN3K: so treino (sem ID de paciente) -- toda base que nao e o ThyroidXL
    imagens.loc[imagens["fonte"] != "thyroidxl", "conjunto"] = "treino_rede"
    treino = np.where(imagens["conjunto"] == "treino_rede")[0]
    validacao = np.where(imagens["conjunto"] == "validacao")[0]
    teste = np.where(imagens["conjunto"] == "teste")[0]
    rotulo = torch.tensor(imagens["mal"].values, dtype=torch.float32)
    print("===== divisao", repeticao, "| imagens: treino", len(treino), "| validacao", len(validacao), "| teste", len(teste))

    # ---------- modelo: congela tudo, depois libera os ultimos blocos e o fc_norm ----------
    rede = VisionTransformer(img_size=224, patch_size=16, in_chans=3, num_classes=0, embed_dim=768, depth=N_BLOCOS, num_heads=12, mlp_ratio=4, qkv_bias=True, drop_path_rate=0.1, init_values=0.1, use_abs_pos_emb=False, use_rel_pos_bias=True, use_shared_rel_pos_bias=False, use_mean_pooling=True, norm_layer=partial(nn.LayerNorm, eps=1e-6))
    carga = rede.load_state_dict(pesos_usfm, strict=False)
    assert all(chave.startswith("fc_norm") or "relative_position_index" in chave for chave in carga.missing_keys), carga.missing_keys
    for parametro in rede.parameters():
        parametro.requires_grad = False
    ajustaveis = list(rede.blocks[primeiro_ajustado:]) + [rede.fc_norm]
    for parte in ajustaveis:
        for parametro in parte.parameters():
            parametro.requires_grad = True
    cabeca = nn.Sequential(nn.Linear(rede.num_features, CAMADA_OCULTA), nn.ReLU(), nn.Linear(CAMADA_OCULTA, 1))
    modelo = nn.ModuleDict({"backbone": rede, "cabeca": cabeca}).to(dispositivo)
    parametros_backbone = [p for p in modelo["backbone"].parameters() if p.requires_grad]
    print("Parametros ajustados: backbone", sum(p.numel() for p in parametros_backbone), "| cabeca", sum(p.numel() for p in cabeca.parameters()), "| congelados", sum(p.numel() for p in rede.parameters() if not p.requires_grad))
    otimizador = torch.optim.AdamW([{"params": parametros_backbone, "lr": TAXA_BACKBONE}, {"params": modelo["cabeca"].parameters(), "lr": TAXA_CABECA}], weight_decay=0.05)
    agenda = torch.optim.lr_scheduler.CosineAnnealingLR(otimizador, T_max=EPOCAS)
    escalador = torch.amp.GradScaler("cuda", enabled=usar_amp)
    perda_bce = nn.BCEWithLogitsLoss()

    # ---------- treino com parada antecipada pela perda da validacao ----------
    inicio = time.time()
    melhor_perda, melhor_estado, sem_melhora, melhor_epoca = np.inf, None, 0, 0
    for epoca in range(EPOCAS):
        perdas_epoca = {}
        for fase, indices in [("treino", np.random.permutation(treino)), ("validacao", validacao)]:
            modelo.train(fase == "treino")
            # parte congelada sempre em avaliacao -- sem drop path em blocos que nao aprendem
            for parte in [rede.patch_embed] + list(rede.blocks[:primeiro_ajustado]):
                parte.eval()
            soma, n_lotes = 0.0, 0
            for comeco in range(0, len(indices), LOTE):
                lote = indices[comeco:comeco + LOTE]
                if fase == "treino":
                    x = torch.stack([entrada_modelo(aumento(Image.open(imagens.at[i, "recorte"]).convert("RGB"))) for i in lote]).to(dispositivo)
                else:
                    x = torch.stack([entrada_modelo(Image.open(imagens.at[i, "recorte"]).convert("RGB")) for i in lote]).to(dispositivo)
                with torch.set_grad_enabled(fase == "treino"):
                    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=usar_amp):
                        logito = modelo["cabeca"](modelo["backbone"](x)).float().squeeze(1)
                    perda = perda_bce(logito, rotulo[lote].to(dispositivo))
                if fase == "treino":
                    otimizador.zero_grad()
                    escalador.scale(perda).backward()
                    escalador.step(otimizador)
                    escalador.update()
                soma += perda.item()
                n_lotes += 1
            perdas_epoca[fase] = soma / max(1, n_lotes)
        agenda.step()
        print("epoca", epoca + 1, "| perda treino", round(perdas_epoca["treino"], 4), "| perda validacao", round(perdas_epoca["validacao"], 4), "|", round((time.time() - inicio) / 60, 1), "min")
        if perdas_epoca["validacao"] < melhor_perda:
            melhor_perda, melhor_estado, sem_melhora, melhor_epoca = perdas_epoca["validacao"], copy.deepcopy(modelo.state_dict()), 0, epoca + 1
        else:
            sem_melhora += 1
            if sem_melhora >= PACIENCIA:
                print("Parada antecipada na epoca", epoca + 1)
                break
    minutos_treino = round((time.time() - inicio) / 60, 1)
    modelo.load_state_dict(melhor_estado)
    modelo.eval()
    # so as partes ajustadas: o resto e igual ao USFM original
    ajustadas = {chave: valor.half() for chave, valor in melhor_estado.items() if chave.startswith("cabeca.") or chave.startswith("backbone.fc_norm.") or any(chave.startswith("backbone.blocks." + str(i) + ".") for i in range(primeiro_ajustado, N_BLOCOS))}
    torch.save(ajustadas, os.path.join(PASTA_MODELOS, "ajuste_fino_" + str(repeticao) + ".pt"))

    # ---------- logito das imagens da validacao e do teste, sem aumento ----------
    avaliadas = np.concatenate([validacao, teste])
    partes_logito = []
    for comeco in range(0, len(avaliadas), LOTE_PREVISAO):
        x = torch.stack([entrada_modelo(Image.open(imagens.at[i, "recorte"]).convert("RGB")) for i in avaliadas[comeco:comeco + LOTE_PREVISAO]]).to(dispositivo)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=usar_amp):
            partes_logito.append(modelo["cabeca"](modelo["backbone"](x)).float().squeeze(1).cpu().numpy())

    # ---------- previsao do nodulo: media dos logitos ----------
    por_imagem = imagens.loc[avaliadas, ["id_nodulo", "conjunto", "mal"]].copy()
    por_imagem["logito_mlp"] = np.concatenate(partes_logito)
    por_nodulo = por_imagem.groupby(["id_nodulo", "conjunto", "mal"], as_index=False)["logito_mlp"].mean()
    nodulos_validacao = por_nodulo[por_nodulo["conjunto"] == "validacao"]
    fpr, tpr, cortes = roc_curve(nodulos_validacao["mal"], nodulos_validacao["logito_mlp"])
    ba = (tpr + 1 - fpr) / 2
    corte = float(cortes[np.argmax(ba)])
    por_nodulo["maligno_mlp"] = (por_nodulo["logito_mlp"] >= corte).astype(int)
    por_nodulo.insert(0, "repeticao", repeticao)
    por_nodulo["corte"] = corte
    por_nodulo["ba_validacao"] = float(ba.max())
    por_nodulo["melhor_epoca"] = melhor_epoca
    por_nodulo["minutos_treino"] = minutos_treino
    por_nodulo.to_csv(caminho_previsoes, index=False)
    nodulos_teste = por_nodulo[por_nodulo["conjunto"] == "teste"]
    print("divisao", repeticao, "| melhor epoca", melhor_epoca, "| treino", minutos_treino, "min | acuracia balanceada: validacao", round(ba.max(), 3), "teste", round(balanced_accuracy_score(nodulos_teste["mal"], nodulos_teste["maligno_mlp"]), 3), "| AUC", round(roc_auc_score(nodulos_teste["mal"], nodulos_teste["logito_mlp"]), 3))
    del modelo, melhor_estado
    if dispositivo == "cuda":
        torch.cuda.empty_cache()

# ---------- desempenho no teste das divisoes feitas ----------
linhas = []
for repeticao in range(10):
    caminho = os.path.join(PASTA_SAIDA, str(repeticao) + "_previsoes_mlp.csv")
    if not os.path.exists(caminho):
        continue
    previsoes = pd.read_csv(caminho)
    nodulos_teste = previsoes[previsoes["conjunto"] == "teste"]
    linhas.append({"repeticao": repeticao, "modelo": "mlp_ajuste_fino", "corte": previsoes["corte"].iloc[0], "ba_validacao": previsoes["ba_validacao"].iloc[0],
        "acuracia_balanceada": balanced_accuracy_score(nodulos_teste["mal"], nodulos_teste["maligno_mlp"]), "auc": roc_auc_score(nodulos_teste["mal"], nodulos_teste["logito_mlp"]),
        "sensibilidade": recall_score(nodulos_teste["mal"], nodulos_teste["maligno_mlp"], pos_label=1), "especificidade": recall_score(nodulos_teste["mal"], nodulos_teste["maligno_mlp"], pos_label=0),
        "malignos_previstos": nodulos_teste["maligno_mlp"].mean(), "n_teste": len(nodulos_teste), "melhor_epoca": previsoes["melhor_epoca"].iloc[0], "minutos_treino": previsoes["minutos_treino"].iloc[0]})
resultados = pd.DataFrame(linhas)
resultados.to_csv(os.path.join(PASTA_SAIDA, "resultados_por_divisao.csv"), index=False)
pd.set_option("display.width", 220)
print(resultados[["repeticao", "acuracia_balanceada", "auc", "sensibilidade", "especificidade", "melhor_epoca", "minutos_treino"]].round(3).to_string(index=False))
print("Acuracia balanceada no teste:", round(resultados["acuracia_balanceada"].mean(), 3), "+-", round(resultados["acuracia_balanceada"].std(), 3))
print("Ajuste fino feito para", len(resultados), "divisoes.")
print("Salvo em:", PASTA_SAIDA)
