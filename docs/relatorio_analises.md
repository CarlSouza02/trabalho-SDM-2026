# Relatório de análises: GAS sazonal para a carga diária do SIN

Segue o roteiro do trabalho final (PUC-Rio/DEE, Score Driven Models 2026) e fecha as issues
[#2](https://github.com/CarlSouza02/trabalho-SDM-2026/issues/2),
[#3](https://github.com/CarlSouza02/trabalho-SDM-2026/issues/3) e
[#6](https://github.com/CarlSouza02/trabalho-SDM-2026/issues/6).
Usa a auditoria da base (issue #1, [`auditoria_base_ons.md`](auditoria_base_ons.md)) e os benchmarks e diagnósticos do Carlos
(issues #4, #5 e #7, [`contribuicoes/carlos/`](../contribuicoes/carlos/)).
Código em [`analises/`](../analises/); todas as tabelas e figuras abaixo estão em [`resultados/`](../resultados/).

**Resumo dos resultados**

- O modelo escolhido pelo BIC no treino é o **GAS-t-sigma**: log da carga com distribuição t de Student, um nível de longo prazo integrado, um componente transitório AR(1) e escala (volatilidade) dinâmica, todos movidos pelo score, mais dia da semana, feriados e Fourier anual com K = 2.
- **Fora da amostra, o GAS é o melhor modelo nos dois testes e nos três horizontes.** O CRPS do GAS-t-sigma fica de 25% a 33% abaixo do SARIMA, o melhor benchmark: 757 contra 1.091 MWmed em h = 1 no Teste 1, e 1.704 contra 2.541 em h = 14. O erro absoluto médio em h = 1 fica em 1,4% da carga. Pelo teste de Diebold–Mariano, a vantagem sobre todos os benchmarks é significativa (p < 0,001). As quatro variantes do GAS não diferem entre si de forma significativa.
- **O GAS absorve a mudança de definição de 29/04/2023 sem precisar de dummy:** depois dessa data, o viés em h = 1 no Teste 1 é de apenas +0,03%. Os modelos com nível estacionário (AR1, ARX1) erram para baixo, de 12% a 15% em h = 14.
- **Limitações:** os intervalos de 90% cobrem de 85% a 92% das observações, um pouco abaixo do nominal em h = 1 e h = 7. Os resíduos quantílicos ainda têm autocorrelação pequena e significativa, a maior no lag 7 (0,17), sinal de que o padrão semanal muda ao longo do tempo.

---

## 1. Introdução e motivação

A carga diária do SIN é a principal entrada do planejamento e da programação da operação (despacho, intercâmbios entre subsistemas, reserva). Prever a carga com sua incerteza (intervalos, quantis, cenários) importa mais que a previsão pontual, porque o custo de errar para cima e para baixo é assimétrico. A série combina tendência, ciclos semanal e anual, feriados, choques (COVID-19, greves, apagões) e mudanças de definição da própria ONS. Esse é o cenário em que modelos *score-driven* (GAS/DCS) são atraentes: os parâmetros variam no tempo seguindo o score da densidade preditiva, o que dá atualização robusta a outliers quando a distribuição tem caudas pesadas (Creal, Koopman e Lucas, 2013; Harvey, 2013).

A revisão de trabalhos similares está em [`literatura/revisao_bibliografica_SDM_ONS.md`](../literatura/revisao_bibliografica_SDM_ONS.md) e [`literatura/referencias_SDM_ONS.bib`](../literatura/referencias_SDM_ONS.bib).

## 2. Modelo

### 2.1 Equações

Seja $l_t = \log y_t$, com $y_t$ a carga do SIN em MWmed. O modelo é:

$$
l_t = \mu_t + \psi_t + x_t'\gamma + \sigma_t\,\varepsilon_t,\qquad \varepsilon_t \sim t_\nu \ \text{(escala unitária)}
$$

$$
\mu_{t+1} = \mu_t + \alpha\, s_t,\qquad
\psi_{t+1} = \rho\,\psi_t + \alpha_\psi\, s_t,\qquad
\log\sigma_{t+1} = (1-\phi)\,\bar f + \phi \log\sigma_t + \kappa\, s^{\sigma}_t
$$

Os scores, escalados pela inversa da informação de Fisher, com $e_t = l_t - \mu_t - \psi_t - x_t'\gamma$ e $w_t = e_t^2/\sigma_t^2$:

$$
s_t = \left(1+\tfrac{3}{\nu}\right)\frac{e_t}{1 + w_t/\nu},\qquad
s^{\sigma}_t = \frac{\nu+3}{2\nu}\left[\frac{(\nu+1)\,w_t}{\nu + w_t} - 1\right].
$$

No caso normal ($\nu\to\infty$), $s_t = e_t$ e $s^\sigma_t = (w_t-1)/2$.

$x_t$ contém:

- dummies de dia da semana (segunda é a referência);
- feriados nacionais em dia útil e no sábado;
- Natal e Ano Novo e suas vésperas;
- Carnaval e Quarta de Cinzas;
- pontes;
- dias úteis entre o Natal e o Ano Novo;
- $K$ harmônicos anuais na fração do ano, $\tau_t = (\text{dia do ano}-1)/\text{dias do ano}$, que trata os anos bissextos;
- degraus nas datas de mudança de definição da ONS que caem dentro do treino;
- dummies para outliers.

Inicialização explícita: $\mu_1$ é estimado, $\psi_1 = 0$ e $\log\sigma_1 = \bar f$.

### 2.2 Justificativa da dinâmica

| Componente | Por quê | Evidência |
|---|---|---|
| Nível $\mu_t$ integrado | A carga cresce cerca de 30% em 2016–2026 e tem degraus (COVID-19, definições de 2021 e 2023). Um nível que reverte à média puxa as previsões para o passado. | Com um nível único estacionário, o modelo vira um ARMA(1,1) com β = 0,85 e reverte à média de 2016–2022. Os benchmarks AR1 e ARX1, que têm esse problema, erram de −10% a −15% em h = 14. |
| Transitório $\psi_t$ | Choques de clima e atividade duram alguns dias. | ρ ≈ 0,75: meia-vida de cerca de 2,4 dias. Pelo BIC, dois componentes vencem um componente estacionário (ΔBIC = −29) e um passeio aleatório (ΔBIC = −187) ([`estrutura_nivel.csv`](../resultados/gas/estrutura_nivel.csv)). |
| t de Student | Feriados mal capturados, apagões e greves geram caudas pesadas. Com a t, o score é limitado e esses dias movem pouco o nível. | O log-lik sobe 342 pontos de N para t sem dummies ([`comparacao_modelos.csv`](../resultados/gas/comparacao_modelos.csv)). |
| Escala $\sigma_t$ dinâmica | A incerteza é maior em épocas de festas, de transição de estação e de choques. | O log-lik sobe mais 108 pontos; φ = 0,59 e κ = 0,20, ambos significativos. |

### 2.3 Validação do algoritmo de previsão por simulação (SMC) no AR(1)

Exercício pedido no roteiro ([`analises/smc_ar1.py`](../analises/smc_ar1.py)): AR(1) com φ = 0,8, σ² = 1, y₀ = 0 e T = 200. A partir de $y_T$, simulamos M trajetórias passo a passo: cada valor de $y_{t+k}$ é gerado a partir do valor simulado de $y_{t+k-1}$. Comparamos o resultado com $N(\phi^k y_T,\ \sigma^2(1-\phi^{2k})/(1-\phi^2))$.

| k | média analítica | média SMC (M = 1000) | variância analítica | variância SMC | maior erro de quantil |
|---:|---:|---:|---:|---:|---:|
| 1 | −0,616 | −0,583 | 1,000 | 1,021 | 0,060 |
| 2 | −0,493 | −0,501 | 1,640 | 1,688 | 0,080 |
| 5 | −0,252 | −0,262 | 2,480 | 2,441 | 0,135 |
| 10 | −0,083 | −0,056 | 2,746 | 2,705 | 0,149 |
| 20 | −0,009 | 0,011 | 2,777 | 2,852 | 0,110 |

Considerando k = 1 a 20, o erro máximo de quantil cai de 0,18 (M = 1.000) para 0,07 (M = 10.000) e 0,02 (M = 100.000), na taxa de Monte Carlo 1/√M. Os desvios da média nunca passam de 2,4 erros-padrão de Monte Carlo. As diferenças são desprezíveis, então o algoritmo está correto e foi adaptado ao GAS: o score de cada trajetória atualiza $\mu$, $\psi$ e $\sigma$ dessa trajetória ([`AdaptadorGAS.simulate`](../analises/gas.py)).

![SMC x analítico](../resultados/smc_ar1/smc_ar1.png)

## 3. Dados

- **Fonte:** ONS, Dados Abertos, *Carga de Energia Diária*, licença CC-BY. A origem, a URL, o dicionário e a auditoria estão em [`auditoria_base_ons.md`](auditoria_base_ons.md).
- **Unidade:** MWmed. O SIN é a soma dos subsistemas SE, S, NE e N.
- **Período:** 2016-01-01 a 2026-11-04 (3.961 dias), na planilha versionada usada por todos os modelos.
- **Divisão:**
  - treino: 2016–2022 (2.557 dias);
  - Teste 1: 2023–2024 (731 dias);
  - Teste 2: 2025-01-01 a 2026-11-04 (673 dias).

Figuras e tabelas em [`resultados/eda/`](../resultados/eda/) ([`analises/eda.py`](../analises/eda.py)):

![Série diária](../resultados/eda/serie_diaria.png)

**Comportamentos dignos de nota:**

- Tendência de alta, mas não linear: estável em 2016–2019, queda com a COVID-19 em mar–mai/2020 (−8% depois do ajuste sazonal), recuperação em 2021 e crescimento forte em 2023–2024 (+7,1% ao ano).
- Dois degraus de definição, de cerca de +5% em mar/2021 e em 29/04/2023, que somam ao crescimento real e não se distinguem dele só olhando a série ([`mudancas_nivel.csv`](../resultados/eda/mudancas_nivel.csv); auditoria, seção 5).
- A amplitude do ciclo anual varia de ano para ano, principalmente no verão. Os picos de calor de 2019, 2024 e 2025 aparecem como valores máximos.
- Outliers concentrados em feriados (Natal e Ano Novo chegam a −22%), além da greve dos caminhoneiros (mai/2018), dos apagões (21/03/2018 e 15/08/2023) e de um valor suspeito em 25/08/2018 (NE −60%).

**Autocorrelação** ([`fac_facp.png`](../resultados/eda/fac_facp.png), [`fac_longa.png`](../resultados/eda/fac_longa.png)):

- A FAC de log(y) decai muito devagar, com ondulação de período 7: não estacionariedade e sazonalidade semanal.
- Em Δlog(y), sobram picos fortes nos lags 7, 14 e 21.
- Em Δ₇ log(y), a FAC é persistente nos lags curtos, e a FAC longa mostra um ciclo de cerca de 365 dias.

**Sazonalidade:**

- O periodograma ([`periodograma.png`](../resultados/eda/periodograma.png)) tem picos em 7,0 dias e nos harmônicos 3,5 e 2,33 dias (forma não senoidal do ciclo semanal), além de 360 e 180 dias (ciclo anual).
- **Semanal:** terça a sexta ficam cerca de 2% a 3% acima da segunda; sábado, −6,5%; domingo, −15% ([`perfil_semanal.png`](../resultados/eda/perfil_semanal.png), [`boxplot_dia_semana.png`](../resultados/eda/boxplot_dia_semana.png)).
- **Anual:** pico em fev–mar (+7%), vale em jun–jul (−6%) ([`perfil_anual.png`](../resultados/eda/perfil_anual.png)).
- **Feriados** (MQO no treino, erro-padrão HAC; [`efeitos_calendario.csv`](../resultados/eda/efeitos_calendario.csv)): feriado em dia útil −12,6%; Natal e Ano Novo −15%; Carnaval −10%; ponte −4,6%. Todos têm |t| > 3.
- **Fourier anual:** num MQO com nível por ano, o BIC escolhe K = 8 ([`selecao_fourier.csv`](../resultados/eda/selecao_fourier.csv)). Dentro do GAS, cujo nível dinâmico já absorve parte do ciclo, o BIC escolhe **K = 2** ([`selecao_K.csv`](../resultados/gas/selecao_K.csv)). Os dois critérios usam só o treino.

**Decisão das componentes sazonais:** a sazonalidade semanal entra por dummies fixas, o ciclo anual por Fourier com K = 2 e os feriados por dummies de calendário. O resíduo de lag 7 (seção 4.1) indica que uma sazonalidade semanal dinâmica é a extensão mais promissora.

## 4. Resultados

### 4.0 Estimação

- **Método:** máxima verossimilhança exata. O gradiente é analítico, calculado por diferenciação reversa (adjunta) do filtro e conferido contra diferenças finitas, com erro relativo de até 1e-6. A otimização usa L-BFGS-B ([`analises/gas.py`](../analises/gas.py)). Os laços do filtro e do gradiente são compilados com numba ([`analises/gas_nucleo.py`](../analises/gas_nucleo.py)): o mesmo código, que também roda em Python puro, fica de 40 a 140 vezes mais rápido, com resultados idênticos.
- **Valores iniciais:** vêm do GAS-N, cujo MLE é obtido exatamente por mínimos quadrados concentrados, porque com score normal o filtro é linear nos coeficientes.
- **Robustez:** são usados 3 inícios diferentes, depois 2 ao reestimar com dummies. Os inícios chegam à mesma log-verossimilhança, exceto um início de cada variante, que fica alguns pontos abaixo; o melhor é o retido.
- **Critério de parada:** variação relativa da função menor que 1e-12, ou gradiente projetado menor que 1e-5. Todos os 16 ajustes (4 variantes × 2 treinos × com e sem dummies) convergiram por um desses critérios, com limite de 20.000 iterações.
- **Erros-padrão:** pela inversa da Hessiana, calculada por diferenças do gradiente analítico. A Hessiana é positiva definida em todos os ajustes.

Comparação no treino 1, com dummies de outlier ([`comparacao_modelos.csv`](../resultados/gas/comparacao_modelos.csv)):

| Modelo | k | logLik(y) | AIC | BIC |
|---|---:|---:|---:|---:|
| GAS-N | 54 | −21.227,5 | 42.563 | 42.879 |
| GAS-N-sigma | 56 | −21.099,8 | 42.312 | 42.639 |
| GAS-t | 48 | −21.172,5 | 42.441 | 42.722 |
| **GAS-t-sigma** | 46 | −21.128,8 | 42.350 | **42.619** |

A log-verossimilhança é a de $y$ (inclui o jacobiano $-\sum l_t$), para ser comparável com modelos em nível. A variante t precisa de menos dummies que a normal: 20 contra 31.

Estimativas do GAS-t-sigma ([`resultados/gas/parametros/`](../resultados/gas/parametros/)):

| Parâmetro | Treino 2016–2022 | Treino 2016–2024 | Interpretação |
|---|---:|---:|---|
| α (nível) | 0,260 (0,037) | 0,221 (0,030) | 22% a 26% de cada surpresa (escalada pelo score) passa ao nível de longo prazo |
| ρ | 0,748 (0,021) | 0,761 (0,017) | transitório com meia-vida de cerca de 2,5 dias |
| α_ψ | 0,903 (0,040) | 0,942 (0,034) | o transitório reage quase totalmente à surpresa |
| ν | 21,3 (3,6) | 21,1 (3,3) | caudas moderadas depois das dummies (sem elas, ν ≈ 10) |
| σ̄ = exp(f̄) | 1,39% | 1,42% | escala típica do erro em log |
| φ | 0,587 (0,090) | 0,469 (0,076) | a volatilidade volta à média em poucos dias |
| κ | 0,195 (0,021) | 0,218 (0,018) | a volatilidade reage a surpresas |
| sábado / domingo | −6,4% / −15,0% | −6,4% / −14,8% | |
| feriado útil / Natal-Ano Novo | −10,1% / −12,8% | −9,8% / −16,8% | |
| Carnaval / ponte | −7,4% / −3,5% | −6,9% / −3,5% | |
| degrau mar/2021 | −1,5% (2,4) | −0,3% (2,5) | não significativo: o nível dinâmico absorve o degrau em poucos dias |
| degrau 29/04/2023 | — | +3,3% (1,1) | significativo; só é identificável no treino 2 |

### 4.i Diagnósticos no treino (PIT e resíduos quantílicos)

Feitos com o módulo de diagnósticos da issue #4 ([`contribuicoes/carlos/issue04/diagnosticos.py`](../contribuicoes/carlos/issue04/diagnosticos.py)). As figuras e tabelas estão em [`resultados/gas/diagnosticos/<treino>/<modelo>/<sem|com>_dummies/`](../resultados/gas/diagnosticos/), e o resumo de todos os testes, em [`diagnosticos_testes.csv`](../resultados/gas/diagnosticos_testes.csv).

| GAS-t-sigma, treino 1 | sem dummies | com dummies |
|---|---:|---:|
| média do PIT (ideal 0,5) | 0,512 | 0,513 |
| variância do PIT (ideal 0,0833) | 0,0787 | 0,0804 |
| AD para U(0,1), p-valor | 0,0005 | 0,0025 |
| \|r_t\| > 3 | 20 | 11 |
| Ljung–Box de r_t, lag 7, p | < 0,001 | < 0,001 |
| Ljung–Box de r_t², lag 7, p | < 0,001 | 0,095 |
| Jarque–Bera de r_t, p | < 0,001 | < 0,001 |

![Diagnósticos GAS-t-sigma, treino 1, com dummies](../resultados/gas/diagnosticos/treino1/GAS-t-sigma/com_dummies/diagnosticos.png)

**Comentários:**

- O PIT fica perto da uniforme em média e variância. A não uniformidade detectada pelo AD é pequena: com n = 2.557, o teste tem poder para desvios mínimos.
- Os resíduos quantílicos têm desvio-padrão 1,00, assimetria −0,3 e excesso de curtose 0,35. O Jarque–Bera rejeita a normalidade, mas o desvio é moderado.
- A autocorrelação de $r_t$ é pequena (|FAC| ≤ 0,08, exceto no lag 7 = 0,17 e no lag 14 = 0,13). Ela indica um padrão semanal que varia no tempo e não é captado por dummies fixas.
- As dummies de outlier (\|r_t\| > 3) melhoram a heterocedasticidade restante: o Ljung–Box de r² no lag 7 passa de p < 0,001 para p = 0,095.
- **Outliers que viraram dummies** ([`treino1_GAS-t-sigma_outliers.csv`](../resultados/gas/parametros/treino1_GAS-t-sigma_outliers.csv)):
  - vésperas e dias de Natal e Ano Novo não captados pelas dummies (por exemplo, 24/12 no sábado);
  - 25/08/2018 (o valor suspeito do NE);
  - 23/03/2020 (início da quarentena);
  - 25/05/2020.

![Componentes filtrados](../resultados/gas/componentes_treino2.png)

### 4.ii e 4.iii Previsões fora da amostra (Teste 1 e Teste 2)

- **Protocolo**, idêntico ao dos benchmarks da issue #5:
  - parâmetros estimados em 2016–2022 para o Teste 1 e reestimados em 2016–2024 para o Teste 2, mantidos fixos dentro de cada teste;
  - filtro atualizado a cada dia com a observação;
  - para cada origem, 1.000 trajetórias SMC, semente 2026, horizontes de 1, 7 e 14 dias;
  - média e mediana preditivas e intervalo central de 90%.
- **Alinhamento:** as origens e datas-alvo foram conferidas contra as previsões do ARX1.
- **Arquivos** ([`analises/previsao_gas.py`](../analises/previsao_gas.py), saídas em [`resultados/previsao/GAS-t-sigma/`](../resultados/previsao/GAS-t-sigma/)):
  - tabela observado × previsto: [`previsoes.csv`](../resultados/previsao/GAS-t-sigma/previsoes.csv) (por dia) e [`observado_x_previsto_mensal.csv`](../resultados/previsao/GAS-t-sigma/observado_x_previsto_mensal.csv) (por mês).

| GAS-t-sigma | h | MAE | RMSE | MAPE ≈ WAPE | MASE | CRPS | cobertura 90% | viés |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Teste 1 | 1 | 1.038 | 1.435 | 1,36% | 0,44 | 757 | 87,1% | +2 |
| Teste 1 | 7 | 2.286 | 2.971 | 2,99% | 0,98 | 1.643 | 85,5% | −323 |
| Teste 1 | 14 | 2.368 | 3.077 | 3,10% | 1,01 | 1.704 | 88,0% | −500 |
| Teste 2 | 1 | 1.085 | 1.468 | 1,35% | 0,43 | 777 | 88,0% | 0 |
| Teste 2 | 7 | 1.976 | 2.524 | 2,46% | 0,79 | 1.411 | 90,8% | −159 |
| Teste 2 | 14 | 2.015 | 2.562 | 2,51% | 0,80 | 1.446 | 92,4% | −239 |

A mediana preditiva tem praticamente o mesmo MAE que a média (diferença de até 8 MWmed).

![Previsões fora da amostra](../resultados/previsao/GAS-t-sigma/previsoes_oos.png)

**PIT fora da amostra** ([`pit_diagnosticos.csv`](../resultados/previsao/GAS-t-sigma/pit_diagnosticos.csv), [`pit_oos.png`](../resultados/previsao/GAS-t-sigma/pit_oos.png)):

- Em h = 1, a média do PIT é 0,53 (Teste 1) e 0,52 (Teste 2), e a variância é 0,086 e 0,088, perto do ideal de 0,083.
- A estatística KS é baixa (0,07 e 0,05), mas o p-valor rejeita a uniformidade no Teste 1 (p = 0,003) e fica no limite no Teste 2 (p = 0,047).
- A variância do PIT um pouco acima de 1/12 é coerente com intervalos um pouco estreitos e cobertura de 86% a 88% nos horizontes curtos.
- Persiste dependência serial no PIT de 1 passo (Ljung–Box p < 0,001), pelo mesmo motivo visto no treino.

**Teste 1 contra Teste 2:** o desempenho é melhor no Teste 2 (CRPS de 1.411 a 1.446 em h = 7 e 14, contra 1.643 a 1.704). O Teste 1 contém o degrau de 29/04/2023, que o modelo estimado até 2022 não conhece, e o forte crescimento de 2023–2024. Ainda assim, o viés do GAS depois do degrau é de apenas +0,03% em h = 1 e −0,44% em h = 14. Antes do degrau, em jan–abr/2023, foi −1,4% em h = 14 ([`teste1_antes_depois_2023_04_29.csv`](../resultados/comparacao/teste1_antes_depois_2023_04_29.csv)).

### 4.iv Comparação com benchmarks

- **Benchmarks** (mesmas datas e horizontes):
  - ingênuo (passeio aleatório em log);
  - passeio aleatório sazonal semanal;
  - AR(1) e ARX(1) com calendário, ambos do Carlos;
  - log-SARIMA(1,1,1)×(1,1,1)₇, também do Carlos.
- **Arquivos:** [`analises/comparar_modelos.py`](../analises/comparar_modelos.py), saídas em [`resultados/comparacao/`](../resultados/comparacao/).

CRPS médio em MWmed (menor é melhor):

| Modelo | T1 h=1 | T1 h=7 | T1 h=14 | T2 h=1 | T2 h=7 | T2 h=14 |
|---|---:|---:|---:|---:|---:|---:|
| **GAS-t-sigma** | 757 | **1.643** | **1.704** | **777** | **1.411** | **1.446** |
| GAS-t | **753** | 1.649 | 1.715 | 777 | 1.415 | 1.446 |
| GAS-N | 777 | 1.644 | 1.712 | 809 | 1.420 | 1.452 |
| GAS-N-sigma | 803 | 1.652 | 1.719 | 807 | 1.418 | 1.453 |
| SARIMA | 1.091 | 2.202 | 2.541 | 1.083 | 1.874 | 2.118 |
| Passeio sazonal semanal | 2.293 | 2.304 | 2.509 | 2.100 | 2.100 | 2.255 |
| ARX1 | 1.591 | 6.934 | 9.287 | 1.086 | 3.644 | 5.774 |
| Ingênuo | 3.187 | 4.311 | 5.900 | 3.205 | 4.354 | 5.967 |
| AR1 | 3.706 | 8.473 | 9.181 | 3.275 | 7.312 | 9.014 |

- **MAE:** o GAS-t-sigma também é o melhor, com 1.038 contra 1.377 do SARIMA em h = 1 no Teste 1. As tabelas de MAE, RMSE, MASE, cobertura, largura e viés estão em CSV e LaTeX em [`resultados/comparacao/`](../resultados/comparacao/).
- **Diebold–Mariano** (HLN, Newey–West com lag max(h−1, 7); [`diebold_mariano_GAS-t-sigma.csv`](../resultados/comparacao/diebold_mariano_GAS-t-sigma.csv)): o GAS-t-sigma tem CRPS e erro absoluto significativamente menores que todos os benchmarks, nos 2 testes e 3 horizontes (p < 0,001). Contra o SARIMA, a estatística DM fica entre −6,0 e −7,9. Entre as variantes do GAS não há diferença significativa a 5%.
- **Cobertura e largura dos intervalos:**
  - o GAS tem intervalos de 90% muito mais estreitos que o SARIMA (largura média de 4.000 a 9.400 contra 7.400 a 15.700 MWmed);
  - a cobertura do GAS é de 85% a 92%; a do SARIMA, de 91% a 94%;
  - o SARIMA é mais conservador, e o GAS ganha em CRPS justamente por ser mais preciso e quase calibrado.

![CRPS por modelo](../resultados/comparacao/crps_por_modelo.png)

**Resultados e falhas, incluindo as mudanças estruturais da fonte** ([`vies_mensal.png`](../resultados/comparacao/vies_mensal.png)):

1. **Modelos com média que reverte (AR1, ARX1)** falham por construção quando o nível sobe: são estimados até 2022 e puxam a previsão para a média do treino. No Teste 1, depois de 29/04/2023, o ARX1 erra −15% em h = 14 e cobre só 1% das observações. É a falha que motivou o nível integrado do GAS.
2. **Modelos com nível que se adapta (GAS, SARIMA, passeios aleatórios)** absorvem os degraus de definição em poucos dias. O GAS faz isso mais rápido e com menos ruído, porque o score t limita o efeito de feriados e outliers sobre o nível.
3. **Em todos os modelos, o pior período é o início do Teste 2 (jan–fev/2025),** com viés de −2% a −8% em h = 14. Isso coincide com a carga recorde da série (95.881 MWmed em 26/02/2025), acima do padrão anual estimado. O GAS também falha aí, mas menos que o SARIMA e o passeio sazonal.
4. **Viés negativo restante do GAS em h = 7 e 14** (−0,3% a −0,6%): a tendência de alta de 2023–2026 não é projetada, porque o nível é um passeio aleatório sem *drift*. Um *drift* dinâmico é uma extensão possível, mas com risco de extrapolar degraus de definição.
5. **Cobertura um pouco baixa e dependência no lag 7:** falhas comuns às variantes GAS, ligadas ao padrão semanal fixo.

## 5. Conclusões

1. A estrutura de dois componentes (nível integrado e transitório AR(1)), movida pelo score de uma t de Student com escala dinâmica, descreve bem a carga diária do SIN. É o modelo preferido pelo BIC no treino e o melhor fora da amostra em 5 das 6 combinações de teste e horizonte (na restante, o GAS-t fica 4 MWmed à frente), com CRPS de 25% a 33% abaixo do SARIMA e significância de Diebold–Mariano.
2. O que mais contribui para o ganho é a dinâmica do nível: um nível integrado com atualização robusta absorve as mudanças de definição de 2021 e 2023 sem dummy. A distribuição t e a escala dinâmica melhoram bastante o ajuste no treino (+450 de log-lik), mas o ganho fora da amostra sobre o GAS-N é pequeno e não significativo.
3. As densidades preditivas são quase calibradas: PIT com média de 0,52 a 0,53, variância de 0,086 a 0,088 e cobertura de 85% a 92%, contra 90% nominais. Os intervalos são um pouco estreitos em horizontes curtos.
4. **Próximos passos:**
   - sazonalidade semanal dinâmica movida pelo score, para tratar a autocorrelação no lag 7;
   - efeitos de feriado que dependam do dia da semana;
   - temperatura como regressor;
   - reconciliação das previsões regionais com o SIN.

## Reprodução

```bash
cd analises
python smc_ar1.py && python eda.py && python estimar_gas.py && python previsao_gas.py && python comparar_modelos.py
```

Com numba, a estimação leva cerca de 3 a 4 minutos (4 variantes × 2 treinos × com e sem dummies) e as previsões, cerca de 3 minutos. Sem numba, o mesmo código roda em Python puro, mas a estimação passa de 20 minutos. Todos os sorteios usam a semente 2026.

## Referências

- Creal, D., Koopman, S. J., & Lucas, A. (2013). Generalized autoregressive score models with applications. *Journal of Applied Econometrics*, 28(5), 777–795.
- Harvey, A. C. (2013). *Dynamic Models for Volatility and Heavy Tails*. Cambridge University Press.
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *JBES*, 13(3), 253–263; Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *IJF*, 13(2), 281–291.
- Dunn, P. K., & Smyth, G. K. (1996). Randomized quantile residuals. *JCGS*, 5(3), 236–244.
- ONS. *Carga de Energia Diária*, Dados Abertos (CC-BY).
