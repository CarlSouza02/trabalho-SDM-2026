# Atualização integrada — Carlos + Gabriel

10/12/2026

## Base integrada
A branch `carlos/issues-04-05-07` incorpora o trabalho de Carlos nas issues #4, #5 e #7 e as análises de Gabriel das issues #1, #2, #3 e #6. O código GAS, diagnósticos, previsões OOS e benchmarks usam o mesmo protocolo e os mesmos períodos de teste.

## #1 — Auditoria ONS
Concluída. Cobertura, duplicações, soma SIN = SE + S + NE + N, mudanças de definição em 2021/2023, extremos e estatísticas anuais estão documentados.

## #2 — EDA e sazonalidades
Concluída. Tendência, FAC/FACP, periodograma, sazonalidade semanal/anual, Fourier e efeitos de calendário estão implementados e documentados.

## #3 — Modelo GAS sazonal
Concluída. Quatro variantes GAS foram estimadas; o modelo selecionado por BIC é GAS-t-sigma, com nível integrado, componente transitório AR(1), escala dinâmica e Fourier K=2.

## #4 — Diagnósticos e outliers
Concluída como entrega. A infraestrutura de Carlos foi aplicada ao GAS definitivo, com PIT, resíduos quantílicos, normalidade, Ljung-Box, resíduos quadráticos e comparação antes/depois das dummies de outlier.
Limitação científica mantida no relatório: ainda há autocorrelação residual, sobretudo semanal, e cobertura ligeiramente abaixo do nominal.

## #5 — Previsão OOS
Concluída. Teste 1 (2023-2024), Teste 2 (2025-2026), horizontes 1/7/14, 1000 trajetórias, semente 2026, média/mediana, MAE, RMSE, MASE, WAPE, CRPS, cobertura, largura e viés.

## #6 — Benchmarks
Concluída. GAS comparado em datas/horizontes idênticos contra naive, passeio sazonal, AR(1), ARX(1) e SARIMA, incluindo Diebold-Mariano. GAS-t-sigma tem o melhor ranking médio de CRPS e vence 5 das 6 células teste-horizonte.

## #7 — Relatório, slides e reprodutibilidade
Parcialmente concluída.
- [x] Relatório técnico completo com dados, modelo, estimação, diagnósticos, OOS, benchmarks e conclusões.
- [x] Referências bibliográficas e requirements versionados.
- [x] Semente de simulação e pipeline principal documentados.
- [x] Versionar a fonte LaTeX do relatório em `docs/relatorio_pdf/relatorio_completo.tex`.
- [x] Compilar o PDF reconstruído sem warnings/erros LaTeX e confirmar abertura local.
- [ ] Fazer revisão visual final página a página do PDF.
- [ ] Versionar a apresentação Beamer final.
- [x] Versionar `docs/relatorio_pdf/gerar_tabelas.py`.
- [x] Registrar tempo computacional: estimação ~3–4 min com numba; previsão/SMC ~3 min no ambiente de desenvolvimento.
- [x] Checklist explícito do roteiro do professor: literatura aplicada, pseudocódigo k-passos e tabela observado x previsto incorporados ao relatório.
- [ ] Fazer a revisão final de coerência entre README, relatório, tabelas e resultados.
- [ ] Integrar a branch final em `main` após a revisão.

## Estado científico
As análises necessárias para o trabalho estão prontas. As pendências restantes são apresentação, revisão visual/coerência final e merge em `main`.
