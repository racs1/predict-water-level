# Previsão do volume semanal de barragens da RMR — código da versão final da dissertação (rev8)

Esta pasta tem o código que gera todos os resultados da **versão final** da dissertação:

> SILVA, Rodolfo Amorim Correia da. *Previsão de Volume de Água em Barragens da Região Metropolitana do Recife: Uma Abordagem Híbrida Baseada em Ensembles de Aprendizado de Máquina*. Dissertação (Mestrado em Engenharia da Computação), PPGEC/POLI-UPE, 2026.

O código da versão apresentada à banca (rev7) continua na raiz do repositório, sem alterações. A rev8 corrige e amplia o protocolo experimental a partir dos apontamentos da banca:

- O pré-processamento passou a ser causal: as semanas faltantes recebem o último valor observado, sem interpolação com valores futuros.
- A validação foi dividida em duas partições: uma seleciona os hiperparâmetros (val-hiper) e a outra estima os pesos do *ensemble* (val-pesos).
- Todos os modelos são avaliados nas mesmas 172 semanas de teste. O teste é o mesmo da rev7.
- Os pesos do NNLS são normalizados *a posteriori*. A variante com soma 1 imposta (SLSQP) também é avaliada.
- O EKLT-adapt. foi reimplementado. Agora ele é treinado apenas no treino e prevê um passo à frente com janelas de valores observados.
- Foram adicionadas novas análises: Diebold–Mariano por barragem, BDS, correlação dos erros e ablação, períodos críticos, sensibilidade ao pré-processamento, e custo computacional do sistema completo, com todos os modelos em CPU.

## Dados

Os dados são registros diários do volume acumulado das 10 barragens do Sistema de Abastecimento da RMR, de 24/06/2009 a 09/12/2025. Eles pertencem à **Companhia Pernambucana de Saneamento (COMPESA)** e **não estão neste repositório**. Podem ser obtidos mediante solicitação formal à COMPESA.

Os scripts esperam uma planilha Excel **nesta pasta**, com o nome:

```
Histórico - Volume de Acumulação Barragens RMR - Dez.2025.xlsx
```

O formato esperado é uma coluna `Timestamp` com a data e uma coluna por barragem com o volume em m³: `BITA`, `BOTAFOGO`, `CARPINA`, `DUAS UNAS`, `GOITÁ`, `PIRAPAMA`, `SICUPEMA`, `TAPACURÁ`, `UTINGA` e `VÁRZEA DO UNA`.

O `.gitignore` na raiz do repositório impede que planilhas e saídas sejam enviadas ao repositório por engano.

## Ambiente

- Python 3.11.9. As versões das bibliotecas estão em `requirements.txt` e na tabela do Apêndice A da dissertação.
- Todos os modelos rodam em CPU. O `pipeline_v2.py` desativa a GPU para padronizar a medição de tempo.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Execução

Rode os comandos a partir desta pasta, nesta ordem:

```bash
# 1. Rodada principal: 9 modelos x 10 barragens; gera saida_v2/
python pipeline_v2.py

# 2. Sensibilidade ao pré-processamento: interpolação temporal, só os modelos clássicos; gera saida_v2_preproc_time/
python pipeline_v2.py --preproc time --somente-classicos --saida saida_v2_preproc_time

# 3. Análises estatísticas sobre as duas rodadas
python analise_v2.py --saida saida_v2
python analise_v2.py --saida saida_v2_preproc_time

# 4. Tabelas LaTeX, figuras e números citados na dissertação; gera saida_tex/
python gerar_tex_v2.py
```

Para um teste rápido com uma única barragem, use `python pipeline_v2.py --barragens 1 --saida saida_teste`.

A rodada principal levou cerca de 1h15 em CPU (Intel Core 7 240H, 16 threads). O pipeline grava *checkpoints* por barragem em `saida_v2/checkpoints/`. Se a execução for interrompida, ela recomeça da barragem seguinte. Para refazer tudo do zero, apague essa pasta.

A semente aleatória é fixa (42) para NumPy, `random`, TensorFlow e PyTorch. Ainda assim, os modelos baseados em redes neurais profundas podem ter pequenas variações entre execuções, por não determinismo das bibliotecas. A dissertação reconhece isso como limitação.

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `pipeline_v2.py` | Pipeline da rev8: pré-processamento, divisão 60/10/10/20, modelos, *ensemble* NNLS, métricas, tempos e exportação das previsões |
| `pipeline_rev7.py` | Módulo da rev7, mantido sem alterações. Fornece as classes de modelos e métricas que o `pipeline_v2.py` importa |
| `analise_v2.py` | Friedman/Nemenyi (autorank), Diebold–Mariano, BDS, pesos e ablação, correlação dos erros, períodos críticos |
| `gerar_tex_v2.py` | Gera as tabelas e as figuras da dissertação a partir das saídas acima. Nenhum número do texto foi digitado à mão |
| `requirements.txt` | Versões das bibliotecas |

## Correspondência com a dissertação

| Saída (`saida_tex/`) | Elemento da dissertação |
|---|---|
| `tabelas/tab_resultados_mse.tex`, `tab_resultados_mape.tex`, `tab_resultados_mae.tex` | Cap. 4, Resultados: desempenho no teste (MSE, MAPE e MAE) |
| `tabelas/tab_summary_population_MSE.tex`, `tab_summary_population_MAPE.tex`; `figuras/v2_cd_mse.png`, `v2_cd_mape.png` | Cap. 4, Friedman/Nemenyi: sumário das populações e diagramas CD |
| `tabelas/tab_diebold_mariano.tex` | Cap. 4, Diebold–Mariano por barragem |
| `tabelas/tab_criterio_h1.tex` | Cap. 4, Verificação da hipótese de pesquisa |
| `tabelas/tab_pesos_ensemble.tex`, `tab_ablacao.tex` | Cap. 4, Pesos do *ensemble* e estratégias de combinação |
| `tabelas/tab_correlacao_erros.tex` | Cap. 4, Complementaridade dos componentes |
| `tabelas/tab_bds.tex` | Cap. 4, Evidência de não linearidade |
| `tabelas/tab_periodos_criticos.tex` | Cap. 4, Desempenho em períodos críticos |
| `tabelas/tab_sensibilidade_preproc.tex` | Cap. 4, Sensibilidade ao tratamento das semanas faltantes |
| `tabelas/tab_tempo_computacional.tex` | Cap. 4, Custo computacional |
| `tabelas/tab_datas_corte.tex` | Apêndice A, Datas de corte das partições |
| `figuras/v2_previsoes_teste.png` | Cap. 4, Previsões do modelo proposto no teste |
| `numeros_texto.txt` | Números citados no texto do Cap. 4 e da Conclusão |

### Códigos citados nos comentários do código

- **D1 a D10:** correções do protocolo da rev7 (por exemplo, D1 é o pré-processamento causal e D3 é a validação dividida).
- **E2 a E9:** experimentos complementares: E3 é o teste BDS, E4 o NNLS restrito, E5 a correlação dos erros e a ablação, E6 a sensibilidade ao pré-processamento, E7 os períodos críticos e E9 o Diebold–Mariano.
