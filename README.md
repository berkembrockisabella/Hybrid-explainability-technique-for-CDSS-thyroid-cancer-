# Base de nódulos de tireoide a partir de ultrassom

Este repositório transforma **imagens de ultrassom de tireoide** numa **tabela**: uma linha por nódulo, com as características do léxico ACR TI-RADS (as que o radiologista usa para pontuar o risco), o contexto clínico quando a base tiver e o rótulo de malignidade. A tabela alimenta o restante da dissertação: MLP → SHAP → ∂ILP.

As bases com malignidade (ThyroidXL e TN5000) não trazem as características ACR anotadas. Por isso um modelo, o **extrator**, aprende as características numa base que as tem anotadas (STN) e depois as **prevê** no ThyroidXL e no TN5000.

| Documento | Para que serve |
|---|---|
| `docs/protocolo_base.md` | todas as decisões de método e o porquê de cada uma |
| `docs/dicionario_base_final.md` | cada coluna da base final e quanto confiar nela |
| `docs/log_experimento.md` | o que foi feito e medido, dia a dia, inclusive o que foi descartado |

## O que é previsto: as características ACR TI-RADS e o nível TR

O ACR TI-RADS é o sistema do American College of Radiology para classificar o risco de um nódulo de tireoide no ultrassom. O radiologista descreve o nódulo em cinco categorias, e cada descrição vale pontos:

| Característica | Opções (pontos) | Coluna na base |
|---|---|---|
| Composição | cístico ou espongiforme (0); misto, cístico e sólido (1); sólido (2) | `composition` |
| Ecogenicidade (brilho em relação à tireoide) | anecoico (0); hiper ou isoecoico (1); hipoecoico (2); muito hipoecoico (3) | `echogenicity` |
| Forma (no corte transversal) | mais largo que alto (0); mais alto que largo (3) | `shape` |
| Margem (contorno) | lisa ou mal definida (0); lobulada ou irregular (2); extensão para fora da tireoide (3) | `margin` |
| Focos ecogênicos (pontos brilhantes) | nenhum (0); macrocalcificação (1); calcificação periférica, em anel (2); foco puntiforme (3) | `foci_macro`, `foci_rim`, `foci_punctate` |

Os focos podem coexistir, e os pontos deles se somam; por isso cada tipo é uma saída sim/não do extrator. A base guarda cada característica já em pontos ACR.

A **soma dos pontos** dá o **nível TR**, de TR1 (benigno) a TR5 (altamente suspeito): 0 ou 1 ponto é TR1, 2 é TR2, 3 é TR3, de 4 a 6 é TR4 e 7 ou mais é TR5. O nível TR não é uma coluna da base, que guarda as características separadas, porque o ∂ILP vai raciocinar sobre elas. Ele é usado aqui só como **checagem**: o ThyroidXL informa o nível TR que os radiologistas deram a cada nódulo, então dá para somar os pontos previstos pelo extrator e comparar com o nível informado. Como o ThyroidXL não tem as características anotadas, essa é a única referência de acerto dentro da base final.

## Montagem da base

```mermaid
flowchart TD
    A["Imagens originais<br/>STN, Stanford, ThyroidXL, TN5000"] --> B["Auditoria e limpeza<br/>formato comum, calipers removidos"]
    B --> C["Máscara do nódulo pelo MedSAM<br/>e recorte com 30% de margem"]
    C --> D["STN: treino do extrator<br/>5 dobras por paciente, 3 sementes"]
    D --> E["Escolha do extrator<br/>validação cruzada, Stanford e nível TR do ThyroidXL"]
    E --> F["Previsão no ThyroidXL e no TN5000<br/>média dos 15 modelos"]
    C --> G["Forma: regra da razão<br/>altura/largura da máscara"]
    F --> H["base_final.csv<br/>9.079 nódulos"]
    G --> H
    I["Foco periférico:<br/>InceptionV3 congelada"] --> H
    H --> J["Checagens indiretas<br/>Grad-CAM, nível TR, vazamento da fonte"]
```

| Base | Papel | Características ACR anotadas | Malignidade |
|---|---|---|---|
| STN | treino e teste interno do extrator | sim | não |
| Stanford Cine-clip | teste externo do extrator | sim | sim |
| ThyroidXL, TN5000 | base final (só recebem a previsão) | não (o ThyroidXL tem o nível TR) | sim |

## Resultados

**Escolha do backbone** (validação cruzada na STN, F1 macro médio das 7 saídas). Os cinco empatam dentro do desvio entre sementes, e pela regra do protocolo fica o mais simples, o MobileNetV2 (2,2 M de parâmetros).

| USFM | InceptionV3 | MobileNetV2 | EfficientNet-B3 | DenseNet121 |
|---|---|---|---|---|
| 0,723 | 0,717 | 0,711 | 0,707 | 0,703 |

**Ajustes testados no MobileNetV2.** Como a base final está toda fora da STN, a escolha final priorizou as medidas fora dela (protocolo, adendo da 9.5).

| Configuração | cv (STN) | Stanford | TR calculado igual ao informado (ThyroidXL) | diferença média de nível, calculado − informado |
|---|---|---|---|---|
| referência | 0,711 | 0,449 | 43,8% | +0,55 |
| LP-FT | 0,674 | 0,427 | 39,3% | +0,68 |
| **BatchNorm fixa (escolhida)** | 0,679 | **0,487** | **50,7%** | **+0,12** |
| Stanford no treino | 0,674 | (no treino) | 48,6% | +0,35 |
| BatchNorm fixa + Stanford no treino | 0,650 | (no treino) | 40,0% | +0,69 |

**Base final:** 9.079 nódulos, ThyroidXL 4.093 (30% malignos) e TN5000 4.986 (71% malignos).

| Característica | Fonte | F1 cv | F1 Stanford | Confiabilidade |
|---|---|---|---|---|
| composição | extrator | 0,90 | 0,43 | boa na STN, cai fora dela |
| ecogenicidade | extrator | 0,69 | 0,32 | moderada ("muito hipoecoica" nunca é prevista) |
| forma | regra geométrica | 0,93 | | boa |
| margem | extrator | 0,46 | 0,39 | fraca |
| foco macro | extrator | 0,68 | 0,55 | fraca, superestimado |
| foco periférico | InceptionV3 congelada | 0,64 | | fraca, quase nunca previsto |
| foco puntiforme | extrator | 0,68 | 0,55 | moderada, superestimado |

**Checagens da base final** (etapa 10 do protocolo):
- **Nível TR calculado contra o informado no ThyroidXL:** igual em 50,7%, até 1 nível de diferença em 89,7%.
- **Sentido clínico:** a soma dos pontos separa malignos de benignos com AUC 0,86 no ThyroidXL e 0,87 no TN5000 (o TR informado pelos radiologistas do ThyroidXL dá 0,91).
- **Vazamento da fonte:** as características previstas distinguem ThyroidXL de TN5000 com AUC 0,64, menos que a malignidade sozinha (0,71).
- **Caliper:** quase não muda as previsões no TN5000 (AUC 0,56).
- **Grad-CAM:** o modelo olha o nódulo em todas as características, mas a margem não se concentra na borda.

**Principais limitações** (lista completa no protocolo, etapa 12): as características são previstas, não anotadas; o extrator aprende com 473 nódulos de uma única base e cai fora dela; a margem tem baixa concordância até entre radiologistas (kappa 0,34); os focos macro e puntiforme são superestimados.

## Preparação

1. **Python 3.10.** Instale o PyTorch conforme a GPU (https://pytorch.org/get-started/locally/) e depois `pip install -r requirements.txt`.
2. **USFM:** `git clone https://github.com/openmedlab/USFM third_party/USFM` e os pesos `USFM_latest.pth` em `models/usfm/` (link no README do USFM).
3. **MedSAM:** `medsam_vit_b.pth` em `models/medsam/` (github.com/bowang-lab/MedSAM).
4. **Dados** em `data/raw/`:

| Base | Pasta | Como obter |
|---|---|---|
| ThyroidXL | `data/raw/thyroidxl/` | `python src/0_download/01_baixar_thyroidxl.py` (HuggingFace, com login) |
| Stanford Cine-clip | `data/raw/stanford_cine/` | `python src/0_download/02_baixar_stanford_cine.py` (Redivis, cerca de 36 GB) |
| STN | `data/raw/stn/STN_v1/STN_v1/` | Zenodo, doi:10.5281/zenodo.19125693 |
| TN5000 | `data/raw/tn5000/` | https://figshare.com/s/cb6a67f17c04b29e7edd |
| DDTI (só análise exploratória) | `data/raw/ddti/archive/` | https://www.kaggle.com/datasets/dasmehdixtr/ddti-thyroid-ultrasound-images |

**Convenções:** rode sempre da raiz do repositório; não há argumentos de linha de comando, as opções ficam em constantes MAIÚSCULAS no topo de cada script; `data/raw/` nunca é alterado; os scripts longos retomam de onde pararam; o treino (`t1`), o MedSAM (`m1`) e o `a7` precisam de GPU.

## Como rodar

**Só a base final**, se as etapas até o recorte já foram rodadas:
1. `python src/5_extratores/b1_linhas_de_base.py`
2. No topo do `src/5_extratores/t1_treinar.py`: `BACKBONE = "mobilenetv2_100.ra_in1k"`, `DESBALANCEAMENTO = "peso"`, `BN_FIXA = True`, `PREVER_BASE_FINAL = True`, demais opções no padrão. Rodar `python src/5_extratores/t1_treinar.py`.
3. `python src/6_avaliacao/v2_base_final.py`
4. `python src/6_avaliacao/v3_checagens.py`

**Do zero**, na ordem (o número da pasta em `src/` não coincide com o da etapa do protocolo):

```
# etapa 3: auditoria de cada base
python src/1_analise/a1_thyroidxl.py
python src/1_analise/a2_tn5000.py
python src/1_analise/a3_ddti.py
python src/1_analise/a4_stn.py
python src/1_analise/a5_stanford.py

# etapa 4: limpeza e formato comum
python src/2_preprocessamento/p1_thyroidxl.py
python src/2_preprocessamento/p2_tn5000.py
python src/2_preprocessamento/p3_stn.py
python src/2_preprocessamento/p4_stanford.py
python src/2_preprocessamento/p5_brilho_thyroidxl.py
python src/2_preprocessamento/p6_juntar.py

# etapa 3, comparação entre bases (precisa da etapa 4)
python src/1_analise/a6_comparar_bases.py
python src/1_analise/a7_dominio.py

# etapa 5: divisão
python src/3_divisao/d1_dividir.py

# etapa 6: máscara e recorte
python src/4_preparacao/m1_mascaras_medsam.py
python src/4_preparacao/m2_recortes.py

# etapas 7 e 8: linhas de base e treino (uma rodada por configuração, mudando as constantes do t1)
python src/5_extratores/b1_linhas_de_base.py
python src/5_extratores/t1_treinar.py

# etapa 9: avaliação das rodadas
python src/6_avaliacao/v1_avaliar.py            # regra original, pela validação cruzada
python src/6_avaliacao/v6_comparar_rodadas.py   # validação cruzada, Stanford e nível TR do ThyroidXL

# etapa 11: base final; etapa 10: checagens
python src/6_avaliacao/v2_base_final.py
python src/6_avaliacao/v3_checagens.py
python src/6_avaliacao/v4_gradcam.py
```

As configurações de cada rodada do `t1` estão no protocolo (etapa 8 e adendo da 9.5). As opções `LP_FT`, `BN_FIXA`, `TAMANHO` e `COM_STANFORD` acrescentam um sufixo ao nome da rodada; com os valores padrão a rodada é a original. O `v5_corte_de_decisao.py` é uma investigação de 09/10 que não mudou a base.

## Pastas

| Pasta | Conteúdo |
|---|---|
| `src/` | scripts, um por passo |
| `data/raw/`, `data/interim/`, `data/processed/` | dados originais, saídas intermediárias e saídas finais (base em `data/processed/base_final.csv`) |
| `models/` | pesos do USFM e do MedSAM; modelos de cada rodada em `extrator/` |
| `third_party/USFM/` | código do USFM (clonado) |
| `docs/` | protocolo, dicionário, log, artigos e referências do ACR |
| `legado/` | versão anterior do experimento, só para consulta |

Ficam fora do GitHub (`.gitignore`): `data/`, `models/`, `legado/`, `third_party/` e os PDFs de `docs/`.
