# Análises do trabalho (GAS sazonal)

Scripts que completam o roteiro do trabalho final e as issues #2, #3 e #6, integrados aos
benchmarks e diagnósticos do Carlos (`contribuicoes/carlos/`, issues #4, #5 e #7).
O relatório com os resultados está em [`docs/relatorio_analises.md`](../docs/relatorio_analises.md).

## Ordem de execução

Rodar a partir desta pasta, com o ambiente do projeto (precisa de `openpyxl` para ler a planilha; `numba` é opcional, mas deixa a estimação cerca de 6 vezes mais rápida):

```bash
python smc_ar1.py           # seção 2 do roteiro: SMC x solução analítica no AR(1)
python eda.py               # issue #2: FAC/FACP, periodograma, perfis, Fourier, calendário
python estimar_gas.py       # issue #3: estimação, diagnósticos, outliers (~4 min com numba)
python previsao_gas.py      # issue #5: previsões fora da amostra do GAS e do ingênuo
python comparar_modelos.py  # issue #6: tabelas, Diebold-Mariano, efeito da quebra de 2023
```

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `comum.py` | caminhos, leitura da série (mesma planilha dos benchmarks), calendário, Fourier, degraus |
| `gas.py` | modelo GAS: especificação, MLE, erros-padrão, adaptador de previsão (SMC) |
| `gas_nucleo.py` | laços do filtro e do gradiente analítico, compilados com numba (ou Python puro sem numba) |
| `smc_ar1.py` | validação do algoritmo de simulação de previsões k passos à frente |
| `eda.py` | análise exploratória e sazonalidades |
| `estimar_gas.py` | escolha de K e da estrutura do nível, estimação das variantes, diagnósticos, dummies |
| `previsao_gas.py` | previsões nos testes 1 e 2 com o mesmo protocolo dos benchmarks |
| `comparar_modelos.py` | comparação com AR1, ARX1, passeio sazonal, SARIMA e ingênuo |

As saídas vão para `resultados/{smc_ar1,eda,gas,previsao,comparacao}/`.
O cache dos ajustes (`resultados/gas/cache/`) não é versionado.
