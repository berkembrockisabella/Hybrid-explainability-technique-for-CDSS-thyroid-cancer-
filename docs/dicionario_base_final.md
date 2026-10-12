# Dicionário de dados: `data/processed/base_final.csv`

Uma linha por nódulo do ThyroidXL (cerca de 4.093) e do TN5000 (cerca de 4.986). Gerado por `src/6_avaliacao/v2_base_final.py` (protocolo v7, etapa 11). As características ACR são **previstas**, não anotadas. Extrator: MobileNetV2 com BatchNorm fixa (rodada `mobilenetv2_100_peso_lr0.0001_bnfixa`, escolhida em 11/10/2026 pelas medidas fora da STN). A confiabilidade de cada característica vem da validação cruzada no treino da STN e do Stanford (teste externo); fora da STN ela é menor.

## Controle (não entram como variáveis da MLP)

| Coluna | Significado | Valores | Ausências esperadas |
|---|---|---|---|
| `fonte` | base de origem | `thyroidxl`, `tn5000` | nenhuma |
| `id_nodulo` | identificador do nódulo | texto | nenhuma |
| `grupo` | grupo de paciente (divisão da MLP sem vazamento) | texto | nenhuma |
| `split_oficial` | split oficial por paciente do ThyroidXL | `train`, `test` | todo o TN5000 |
| `tinha_caliper` | a imagem tinha caliper antes do inpainting (atalho a checar, etapa 10.5) | 0, 1 | todo o ThyroidXL |

## Características ACR TI-RADS (em pontos ACR)

| Coluna | Valores | Fonte | F1 macro na cv | F1 macro no Stanford | Confiabilidade |
|---|---|---|---|---|---|
| `composition` | 0 cístico ou espongiforme, 1 misto, 2 sólido | extrator | 0,90 | 0,43 | boa na STN, cai fora dela |
| `echogenicity` | 0 anecoico, 1 hiper ou iso, 2 hipo, 3 muito hipo | extrator | 0,69 | 0,32 | moderada (0,90 a 0,93 nas três classes comuns; "muito hipo", 4 nódulos no treino, nunca é prevista) |
| `shape` | 0 mais larga que alta, 3 mais alta que larga | regra: `shape_razao` > 1 | 0,93 | não medido | boa |
| `margin` | 0 lisa ou mal definida, 2 lobulada ou irregular, 3 extensão extratireoidiana | extrator | 0,46 | 0,39 | **fraca** (também a de menor concordância entre radiologistas na literatura) |
| `foci_macro` | 0 não, 1 sim (macrocalcificação, 1 ponto) | extrator | 0,68 | 0,55 | **fraca**: superestimada (no Stanford, 34% previsto contra 12% real) |
| `foci_rim` | 0 não, 1 sim (calcificação periférica, 2 pontos) | InceptionV3 congelada + regressão logística | 0,64 | não medido | **fraca**: quase nunca prevista |
| `foci_punctate` | 0 não, 1 sim (foco puntiforme, 3 pontos) | extrator | 0,68 | 0,55 | moderada, superestimada (no Stanford, 41% previsto contra 31% real) |

Os focos podem coexistir (os pontos se somam); "nenhum foco" é quando os três são 0.

Cada característica tem uma coluna `_conf`: probabilidade da classe prevista (nos focos, probabilidade de "sim"). A forma tem `shape_razao` (razão altura/largura média da máscara do MedSAM) no lugar da confiança.

## Contexto (só ThyroidXL)

| Coluna | Significado | Ausências esperadas |
|---|---|---|
| `size_mm` | tamanho do nódulo em mm | todo o TN5000 |
| `location` | localização | todo o TN5000 |
| `age` | idade | todo o TN5000; 39 no ThyroidXL (idades impossíveis na fonte) |
| `sex` | sexo | todo o TN5000 |

## Rótulo

| Coluna | Significado | Valores |
|---|---|---|
| `mal` | malignidade, da fonte original | 0 benigno, 1 maligno |

## Cuidados no uso

- `fonte` não deve entrar na MLP: o ThyroidXL tem cerca de 70% de benignos e o TN5000 cerca de 71% de malignos.
- `margin`, `foci_macro` e `foci_rim` são as características menos confiáveis; regras do ∂ILP que dependam delas merecem cautela.
- As previsões ainda diferem entre ThyroidXL e TN5000 independentemente da malignidade (etapa 10.4), então a MLP pode aprender parte da fonte pelas características.
- Limitações completas: protocolo, etapa 12.
