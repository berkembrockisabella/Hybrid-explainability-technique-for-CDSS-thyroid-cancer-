# Base de nódulos de tireoide a partir de ultrassom

Este repositório transforma **imagens de ultrassom de tireoide** numa **tabela**: uma linha por nódulo, com as características que o radiologista usa para classificar o risco do nódulo (léxico ACR TI-RADS), o contexto clínico quando a base tiver e o rótulo de malignidade (benigno ou maligno). Essa tabela alimenta o restante da dissertação: uma MLP classifica a malignidade, o SHAP explica a MLP e o ∂ILP induz regras lógicas a partir dessas explicações.

As bases públicas com malignidade (ThyroidXL e TN5000) não trazem as características ACR anotadas. Por isso um modelo, o **extrator**, aprende a reconhecer as características numa base que as tem anotadas (STN) e depois as **prevê** nas imagens do ThyroidXL e do TN5000.

**Resultado atual:** `data/processed/base_final.csv`, com 9.079 nódulos (ThyroidXL 4.093, TN5000 4.986). Antes de usar, leia `docs/dicionario_base_final.md`: as características são previstas, não anotadas, e a confiabilidade varia muito entre elas (boa na composição e na forma, fraca na margem e nos focos macro e periférico).

| Documento | Para que serve |
|---|---|
| `docs/protocolo_base.md` | todas as decisões de método e o porquê de cada uma (versão 7, com as etapas 9.5 e 9.6 revisadas em 11/10/2026) |
| `docs/dicionario_base_final.md` | o que é cada coluna da base final, de onde vem e quanto confiar nela |
| `docs/log_experimento.md` | o que foi feito e medido, dia a dia, inclusive o que foi testado e descartado |
| este README | onde está o código e como rodar |

## Termos usados

| Termo | Significado |
|---|---|
| ACR TI-RADS | sistema do American College of Radiology que pontua 5 categorias do nódulo (composição, ecogenicidade, forma, margem e focos ecogênicos); a soma dos pontos dá o nível de risco, de TR1 a TR5 |
| característica | uma das categorias do ACR TI-RADS; os focos são tratados como três saídas sim/não (macro, periférico e puntiforme) |
| extrator | rede neural pré-treinada (backbone) ajustada para prever as características a partir do recorte do nódulo |
| backbone | rede pré-treinada usada como ponto de partida: quatro CNNs do ImageNet pelo `timm` e o USFM, pré-treinado em ultrassom |
| rodada | um treino completo do extrator com uma configuração (5 dobras × 3 sementes); cada rodada tem uma pasta em `data/processed/5_extratores/` |
| cv | validação cruzada em 5 dobras no treino da STN, separada por paciente |
| teste interno / externo | STN separada antes das dobras / base Stanford, de outro hospital |
| recorte | quadrado em volta do nódulo, com 30% de margem, a partir da máscara do MedSAM |

## Bases

| Papel | Bases | Tem características ACR anotadas? | Tem malignidade? |
|---|---|---|---|
| Treino e teste interno do extrator | STN | sim | não |
| Teste externo do extrator | Stanford Cine-clip | sim | sim |
| Base final (só recebem a previsão do extrator) | ThyroidXL, TN5000 | não (o ThyroidXL tem só o nível TR) | sim |

A DDTI foi analisada e ficou de fora (etapa 3 do protocolo). Outras pastas em `data/raw/` (`thy_wise`, `harvard_acr_tirads`, `thyroid_clean`, `thyus2path`, `tnus`) foram baixadas para avaliação futura e não são usadas pelo código.

## Fluxo

```
imagens originais (data/raw)
  -> auditoria de cada base e comparação entre elas        etapa 3   src/1_analise
  -> limpeza e formato comum (ex.: remove calipers)        etapa 4   src/2_preprocessamento
  -> divisão da STN em treino (5 dobras) e teste           etapa 5   src/3_divisao
  -> máscara do MedSAM e recorte do nódulo                 etapa 6   src/4_preparacao
  -> linhas de base e treino do extrator                   etapas 7 e 8   src/5_extratores
  -> escolha do extrator                                   etapa 9   src/6_avaliacao (v1, v6)
  -> previsão no ThyroidXL e no TN5000 = base final        etapa 11  src/6_avaliacao (v2)
  -> checagens indiretas da base final                     etapa 10  src/6_avaliacao (v3, v4)
```

As checagens (etapa 10) rodam depois da base final (etapa 11) porque precisam dela.

## Preparação

1. **Python e dependências.** Python 3.10 (versão usada no experimento). Instale primeiro o PyTorch conforme a sua GPU (https://pytorch.org/get-started/locally/) e depois o resto: `pip install -r requirements.txt`.
2. **USFM.** `git clone https://github.com/openmedlab/USFM third_party/USFM` (só a arquitetura é usada) e os pesos `USFM_latest.pth` em `models/usfm/`, baixados pelo link indicado no README do repositório oficial (https://github.com/openmedlab/USFM).
3. **MedSAM.** Checkpoint `medsam_vit_b.pth` em `models/medsam/`, conforme o repositório github.com/bowang-lab/MedSAM.
4. **Dados**, em `data/raw/` (as fontes estão nas referências do protocolo, etapa 13):

| Base | Pasta esperada | Como obter |
|---|---|---|
| ThyroidXL | `data/raw/thyroidxl/` | `python src/0_download/01_baixar_thyroidxl.py` (HuggingFace; aceitar os termos da base e fazer `huggingface-cli login` antes) |
| Stanford Cine-clip | `data/raw/stanford_cine/` (`dataset.hdf5`, cerca de 36 GB) | `python src/0_download/02_baixar_stanford_cine.py` (Redivis; login no primeiro uso) |
| STN | `data/raw/stn/STN_v1/STN_v1/` | download manual no Zenodo (doi:10.5281/zenodo.19125693) |
| TN5000 | `data/raw/tn5000/` (`Annotations`, `ImageSets`, `JPEGImages`) | download manual no figshare: https://figshare.com/s/cb6a67f17c04b29e7edd |
| DDTI | `data/raw/ddti/archive/` | download manual no Kaggle: https://www.kaggle.com/datasets/dasmehdixtr/ddti-thyroid-ultrasound-images (só usada na análise exploratória) |

## Convenções

- **Rode sempre da raiz do repositório:** os caminhos dos scripts são relativos a ela.
- **Não há argumentos de linha de comando.** Cada script tem as suas opções em constantes MAIÚSCULAS no topo (por exemplo `BACKBONE` no `t1_treinar.py`); para mudar uma configuração, edite a constante e rode de novo.
- **`data/raw/` nunca é alterado.** Cada etapa lê da anterior e grava em `data/interim/` ou `data/processed/`.
- **Os scripts longos retomam de onde pararam** quando são interrompidos.
- **GPU:** necessária no treino (`t1`), no MedSAM (`m1`) e no `a7`; opcional nos demais. Os scripts foram rodados no Windows.

## Reproduzir só a base final

Se os dados até a etapa 6 já existem (`data/interim/4_preparacao/imagens.csv` e os recortes), o caminho mais curto é:

1. `python src/5_extratores/b1_linhas_de_base.py` (gera os vetores da InceptionV3 usados no foco periférico).
2. No topo do `src/5_extratores/t1_treinar.py`: `BACKBONE = "mobilenetv2_100.ra_in1k"`, `DESBALANCEAMENTO = "peso"`, `BN_FIXA = True`, `PREVER_BASE_FINAL = True` e as demais opções no padrão (`LP_FT = 0`, `TAMANHO = None`, `COM_STANFORD = False`, `PESO_TAREFAS` todos 1.0). Rodar `python src/5_extratores/t1_treinar.py` (GPU).
3. `python src/6_avaliacao/v2_base_final.py`
4. `python src/6_avaliacao/v3_checagens.py`

## Situação de cada etapa

Os números das pastas em `src/` não coincidem com os das etapas do protocolo (as etapas 0 a 2 do protocolo são objetivo, dados e alvos, sem código); a tabela faz a correspondência.

| Etapa do protocolo | Pasta em `src/` | Situação |
|---|---|---|
| 3. Análise exploratória e auditoria | `1_analise/` | auditoria por base concluída (`a1` a `a5`); concluída: comparação entre bases (`a6`), adversarial validation (`a7`) e decisão dos papéis (STN treino, Stanford teste externo, DDTI fora) |
| 4. Limpeza e padronização | `2_preprocessamento/` | concluída (`p1` a `p6`, com `tinha_caliper` no TN5000) |
| 5. Divisão | `3_divisao/` | concluída (`d1`): STN 473 nódulos no treino (5 dobras) e 120 no teste interno; Stanford teste externo |
| 6. Preparação das imagens | `4_preparacao/` | concluída (`m1` MedSAM e bbox nova, `m2` recortes nativos): 18.713 recortes, Dice de 0,87 a 0,92 |
| 7. Linha de base | `5_extratores/` | concluída (`b1`) |
| 8. Modelo e treino | `5_extratores/` | concluída (`t1`): 11 rodadas do desenho original e 4 da investigação de 09 a 11/10 (LP-FT, BatchNorm fixa, Stanford no treino) |
| 9. Avaliação | `6_avaliacao/` | concluída (`v1_avaliar.py`, `v6_comparar_rodadas.py`): modelo escolhido MobileNetV2, peso por classe, taxa 1e-4, BatchNorm fixa (adendo da 9.5, 11/10) |
| 10. Checagens de atalho | `6_avaliacao/` | concluída: `v3_checagens.py` (10.2 a 10.5) e `v4_gradcam.py` (10.1); investigação em `v5_corte_de_decisao.py` |
| 11. Base final | `6_avaliacao/` | concluída (`v2_base_final.py`, 11/10): 9.079 nódulos; extrator MobileNetV2 com BatchNorm fixa, forma pela regra geométrica, periférico pela InceptionV3 congelada |

`src/0_download/` tem os scripts que baixaram ThyroidXL e Stanford (já rodados).

## Como rodar cada etapa, do zero

Na ordem abaixo. Os tempos são aproximados, medidos no computador usado no experimento.

**Etapa 3, auditoria por base**

```
python src/1_analise/a1_thyroidxl.py     # ~30 a 60 min
python src/1_analise/a2_tn5000.py        # ~10 min
python src/1_analise/a3_ddti.py          # ~2 min
python src/1_analise/a4_stn.py           # ~5 min
python src/1_analise/a5_stanford.py      # ~15 a 30 min
```

Saídas em `data/interim/1_analise/<base>/`: `problemas.csv` (um problema por linha), `inventario.csv` (uma imagem por linha), `pares_quase_iguais.csv` e mosaicos para inspeção visual.

**Etapa 3, comparação entre bases e domínio** (depois da etapa 4, porque usa a tabela do formato comum)

```
python src/1_analise/a6_comparar_bases.py   # segundos, sem GPU: DDTI com um contorno, distribuição das classes, soma x nível TR, TR e tamanho
python src/1_analise/a7_dominio.py          # GPU: adversarial validation com o USFM congelado, AUC por par de bases
```

Saídas em `data/interim/1_analise/comparacao/`: `ddti_um_contorno.csv`, `distribuicao_classes.csv`, `resumo_bases.csv`, `tr_e_tamanho.csv`, `vetores_usfm.npz` e `dominio_auc.csv`.

**Etapa 4, limpeza e padronização**

```
python src/2_preprocessamento/p1_thyroidxl.py        # ~30 a 60 min
python src/2_preprocessamento/p2_tn5000.py           # ~10 min; remove os calipers (REGRAVAR = True refaz as imagens)
python src/2_preprocessamento/p3_stn.py              # ~5 min; máscara pelo contorno desenhado
python src/2_preprocessamento/p4_stanford.py         # ~15 a 30 min; 5 quadros de cada cine
python src/2_preprocessamento/p5_brilho_thyroidxl.py # investigação do brilho (depois do p1)
python src/2_preprocessamento/p6_juntar.py           # tabela única e conferências
```

Saídas em `data/interim/2_preprocessamento/`: `<base>.csv`, imagens e máscaras por base, e a tabela única `imagens.csv` (uma linha por imagem, formato comum da etapa 4 do protocolo).

**Etapa 5, divisão**

```
python src/3_divisao/d1_dividir.py   # segundos
```

Saídas em `data/interim/3_divisao/`: `imagens.csv` (tabela da etapa 4 com `divisao`: treino, teste_interno, teste_externo ou base_final; `dobra` de 0 a 4 no treino; `estrato`) e `proporcoes.csv` (estratos por dobra e no teste interno).

**Etapa 6, preparação das imagens**

```
python src/4_preparacao/m1_mascaras_medsam.py   # GPU; máscara do MedSAM e bbox nova; retoma de onde parou
python src/4_preparacao/m2_recortes.py          # sem GPU; recorte nativo com 30% de margem, intensidade pelos percentis 1 e 99 (MONAI)
```

Saídas em `data/interim/4_preparacao/`: `mascaras/` (no tamanho da imagem original), `mascaras.csv` (bbox nova em `bx0` a `by1`, `bbox_origem`, razão altura/largura, Dice), `dice.csv`, `recortes/` e `imagens.csv` (tabela de entrada do treino).

**Etapa 7, linhas de base**

```
python src/5_extratores/b1_linhas_de_base.py   # GPU opcional (só inferência); baixa os pesos do timm na primeira vez
```

Saídas em `data/processed/5_extratores/`: `vetores/<backbone>.npz` (um vetor por nódulo do treino da STN, reaproveitado se o script rodar de novo), `linhas_de_base.csv` (F1 macro com IC por linha de base e característica) e `melhores_linhas_de_base.csv` (referência da regra de aceitação, etapa 9.6).

**Etapa 8, treino** (GPU; no topo do `t1_treinar.py`, mudar as constantes e rodar uma vez para cada linha, na ordem)

| Passo | BACKBONE | DESBALANCEAMENTO | Outras constantes |
|---|---|---|---|
| 1 | `"usfm"` | `"nenhum"`, `"peso"`, `"focal"`, `"sobreamostragem"` (4 rodadas) | |
| 2 | `"densenet121.tv_in1k"`, `"inception_v3.tv_in1k"`, `"mobilenetv2_100.ra_in1k"`, `"efficientnet_b3.ra2_in1k"` | o vencedor do passo 1 (4 rodadas) | |
| 3 | o vencedor do passo 2 | o mesmo | até dois valores de `TAXA_BACKBONE` |
| 4 (adendo da 9.5) | `"mobilenetv2_100.ra_in1k"` | `"peso"` | `LP_FT = 5`; `BN_FIXA = True`; `COM_STANFORD = True` com e sem `BN_FIXA` (uma rodada cada) |

```
python src/5_extratores/t1_treinar.py
```

Saída: `data/processed/5_extratores/<nome da rodada>/previsoes.csv` (uma linha por imagem e semente) e `config.json`; modelos das dobras da primeira semente em `models/extrator/<nome da rodada>/`. O nome ganha um sufixo quando alguma opção muda do padrão (`_lpft5`, `_bnfixa`, `_com_stanford`). Com `PREVER_BASE_FINAL = True` a rodada também prevê o ThyroidXL e o TN5000 (necessário para o `v2` e para o nível TR do `v6`). Com os valores padrão (`LP_FT = 0`, `BN_FIXA = False`, `TAMANHO = None`, `COM_STANFORD = False`) a rodada é idêntica às do desenho original.

**Etapa 9, avaliação** (sem GPU)

```
python src/6_avaliacao/v1_avaliar.py           # regra original (9.5 e 9.6 de 05/10), pela cv
python src/6_avaliacao/v6_comparar_rodadas.py  # adendo da 9.5: cv, Stanford e nível TR do ThyroidXL por rodada
```

Saídas em `data/processed/6_avaliacao/`. Do `v1`: `f1.csv` (F1 macro com IC e desvio entre sementes, por rodada, cenário e característica), `resumo_rodadas.csv` (média do F1 na cv, empate e vencedor pela regra original), `aceitacao.csv` e `confusao_vencedor.csv`; as rodadas com `COM_STANFORD` ficam de fora. Do `v6`: `comparacao_rodadas.csv` (uma linha por rodada, com a diferença para a referência `mobilenetv2_100_peso_lr0.0001`), que decidiu o extrator da base final.

**Etapa 11, base final** (sem GPU; precisa da rodada escolhida com `PREVER_BASE_FINAL = True` e dos vetores da InceptionV3 do `b1`)

```
python src/6_avaliacao/v2_base_final.py   # PREVISOES no topo aponta para a rodada mobilenetv2_100_peso_lr0.0001_bnfixa
```

Saída: `data/processed/base_final.csv`, descrita em `docs/dicionario_base_final.md`. O `v2` importa o PyTorch e o timm (a inferência da InceptionV3 fica em cache em `vetores/`).

**Etapa 10, checagens** (depois da etapa 11)

```
python src/6_avaliacao/v3_checagens.py         # sem GPU: AUC por característica, nível TR, vazamento da fonte e do caliper
python src/6_avaliacao/v4_gradcam.py           # Grad-CAM do modelo da dobra 0; RODADA no topo = a do extrator escolhido
python src/6_avaliacao/v5_corte_de_decisao.py  # investigação de 09/10: regra de decisão sem o peso por classe (não mudou a base)
```

Saídas em `data/processed/6_avaliacao/`: `checagens.csv`, `distribuicao_base_final.csv`, `gradcam/` (um mosaico por característica, com o contorno do MedSAM, e `fracao_central.csv` com as frações no quadrado central, no anel do contorno e no interior) e `corte_de_decisao.csv`.

## Pastas

| Pasta | Conteúdo |
|---|---|
| `src/` | scripts, um por passo, executados de cima para baixo |
| `data/raw/` | dados originais (nunca alterados) |
| `data/interim/` | saídas intermediárias por etapa |
| `data/processed/` | saídas finais por etapa (rodadas do treino em `5_extratores/`, avaliação em `6_avaliacao/`) |
| `models/` | pesos do USFM e do MedSAM; modelos das dobras de cada rodada em `extrator/` |
| `third_party/USFM/` | código oficial do USFM (arquitetura): `git clone https://github.com/openmedlab/USFM third_party/USFM` |
| `docs/` | protocolo, log do experimento, dicionário da base final, artigos e referências do ACR |
| `legado/` | saídas da versão anterior do experimento (v4), só para consulta |

Ficam fora do GitHub (`.gitignore`): `data/`, `models/`, `legado/`, `third_party/` e os PDFs de `docs/artigos/` e `docs/referencias/`.
