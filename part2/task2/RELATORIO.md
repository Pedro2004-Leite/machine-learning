# Task 2 — Classificação multiclasse de Pseudo-nitzschia (PN) — modelo Q1 + R

Métrica principal: **Balanced Accuracy (BAcc, macro recall)** sobre 4 classes
(0 Negligible, 1 Low, 2 Medium, 3 Bloom). Teste escondido: anos 2021–2023, com dados em falta.
Entrega: **Q1 + R com hiperparâmetros escolhidos por CV aninhada (ronda II3)**
(`best_model/model.pkl`, md5 `11ffec382c85842f718196129713bbed`),
reprodutível por `training_code/train.py` a partir de `part2/data/classification_task2_train.csv`.
Avaliação honesta aninhada LOYO6: pooledL **.4408**, min5 **.4667**, 2020 **.4751**,
recalls **.517/.244/.306/.696**, máscara **.4342**; base histórica Q1+R (hiperparâmetros fixos
da exploração): pooledL .4040, min5 .3903, 2020 .5045, máscara .4049.

## 1. Modelo

O preditor final combina dois componentes; o argmax decide a classe:

`p_Q1(c|x) = 0.5·p_L1(c|x) + 0.5·p_N1(c|x)`
`P(3) = sigmoid(0.5·logit(P3_Q1) + 0.5·logit(P3_R))`, classes 0/1/2 mantêm as proporções da Q1.

### Ramo L1 — regressão logística ensacada (4 classes)

- 10 regressões logísticas (`C=0.002`, `max_iter=5000`), média das probabilidades; sementes dos
  membros `offset + 0..9`.
- **90 features explícitas**: resumos por janelas dos 46 lags (`w0_3`, `w4_10`, `w11_20`, `w21_45`,
  `all`) para os 8 grupos satélite em `log(x + 1e-3)`, último valor disponível e idade, tendências,
  médias/desvio de SST e UI, sazonalidade `cos/sin` (1.º e 2.º harmónicos), one-hot de
  `spatial_cluster` e indicadores 0/1 de janela sem satélite. **Sem razões entre grupos e sem
  `CHL_uncertainty`** (ablações HH2/HH3d: 90 features é a receita adoptada).
- Pesos: classes equilibradas (`balanced`), com `w2020 = 1.0` (sem peso extra em 2020).
- Augmentação: **desligada** (`aug_mask` off, escolhido na CV aninhada) e suavização ordinal
  (`±1` classe com peso `0.05`).
- Filtro adversarial: atenuação de features que distinguem anos recentes
  (`strength=3.5`, logística `C=2.0`, `labels="all"`), estimada **só nas linhas de treino** e
  guardada no estado (`adv_scale`).
- Sem offsets de decisão (`decision="none"`): `argmax` directo.

### Ramo N1 — direcção ordinal + densidades gaussianas (trata a classe 1 como faixa)

- A classe 1 é rara e intermitente (41/1063 linhas; 35 só em 2020). O N1 **ignora a classe 1 na
  estimação da direcção**: mapeia 0→0, 2→1, 3→2 (`ymap=-1` para a classe 1) e ajusta uma direcção
  ordinal com `Ridge(alpha=100)` nas classes 0/2/3, pesos equilibrados entre as 3 classes e
  `w2020=1.0`, usando K=10 cópias (aug off; as cópias sem máscara são idênticas).
- A classe 1 é uma **faixa intermédia** entre 0 e 2; a sua densidade vem dos scores OOF das linhas
  de classe 1 quando existem, ou da média dos scores OOF se a classe não estiver no treino.

**Porquê Ridge (e não um modelo mais exótico).** A direcção ordinal é uma regressão sobre
rótulos ordenados 0<1<2; o `Ridge` é apenas uma regressão linear com penalização L2
(`minimizar erro quadrático + α·||w||²`, α=100): convexa, determinística e barata, sem épocas
nem pesos a convergir. O α alto encolhe os 90 coeficientes (features z-scored e correlacionadas)
e evita overfitting com ~600–750 linhas de treino; na prática fica quase linear, adequado ao sinal
fraco da tarefa. O score contínuo é convertido em probabilidades por classe com gaussianas 1D
ajustadas em scores OOF internos (um discriminante linear), pelo que N1 é
"direcção ordinal + faixas de incerteza". A classe 1 é omitida só no ajuste da direcção (é rara e
intermitente: 41 linhas, 35 em 2020) para não torcer a ordem; é recuperada como faixa intermédia
entre 0 e 2. Modelos mais complexos testados (MLP, SVM, etc.) não melhoraram; o Ridge mantém este
ramo estável e reprodutível, sem `Pipeline` nem objetos proibidos. O α=100 é escolhido
por CV aninhada na grelha {10, 30, 100, 300, 1000} (não é um valor fixo da exploração); no
modelo final ficou 100.
- Densidades gaussianas 1D por classe sobre scores OOF internos (`StratifiedKFold(random_state=0)`,
  até 4 folds), desvio-padrão comum e priors iguais: `log d_c ∝ −0.5·((score − μ_c)/σ)²`; `p_N1` é o
  softmax dessas log-densidades.

### Ramo R — classe 3 vs resto em inputs do dia 0

- Regressão logística binária (`C=5`, `liblinear`, `class_weight="balanced"`) nas 14 features do dia
  0: `cos/sin` 1.º e 2.º harmónico, SST, UI, `log(CHL)`, `CHL_uncertainty` e one-hot de zona.
- Treinada em **todas as linhas com `CHL_lag0` medida** (563 linhas, todos os anos 2013–2020); as
  medianas e o z-score vêm só do treino de cada fold. `P(3)` é movido do prior 1/2 (balanced) para
  1/4 com deslocamento `−0.5·log 3` antes da mistura (escolhido por CV aninhada).

### Valores em falta

- As features usam médias/estatísticas *NaN-aware* dos 46 lags; log dos grupos satélite, último valor
  disponível e idade (`age`), e indicadores de janela sem satélite.
- Medianas de preenchimento e parâmetros de z-score são estimados **só nas linhas de treino**
  (`utils.fit_state`) e aplicados no predict (`transform`); nunca se usa o ano held-out.
- As falhas artificiais (`mask_df`) foram desligadas na CV aninhada (`cell=0`, `block=0`); a
  mediana de preenchimento e o z-score continuam a cobrir faltas no teste. SST/UI não faltam no treino, mas o código usa as mesmas
  médias/último valor disponível e preenchimento por mediana (cobre faltas no teste).

## 2. Validação cronológica

- **LOYO6** (leave-one-year-out) nos 6 anos com positivos: **2013, 2015, 2016, 2018, 2019, 2020**
  (805 linhas no total).
- 3 conjuntos de sementes: `(0..9)`, `(10..19)`, `(20..29)`; os números são a média dos 3.
- **2014 (84 linhas), 2015 (57) e 2017 (174) nunca entram no treino do Q1**
  (`drop_years=[2014,2015,2017]`): 2014 e 2017 são só classe 0 (258 linhas) e 2015 tem 1 linha de
  classe 1 e nenhuma de classe 0. Modelo final Q1: **748 linhas** (2013, 2016, 2018, 2019, 2020).
- Máscara de avaliação: `common.mask_df(v, cell=.20, block=.30, sat_only=True, seed=12345+int(o.index[0])+777)`.
- IC95: bootstrap emparelhado por **blocos W2** (runs positivos/zero consecutivos por ano, 2000
  réplicas, 3 séries de seeds).
- Piso de ruído (K1, 10 seeds de augmentação): sd robustL `.0171`, sd pooledL `.0138`; ganhos
  inferiores a ~`.028–.034` são ruído.

## 3. Resultados honestos (3 séries de seeds)

| Ano | n | Q1 só (90 feat) BAcc | Q1 + R BAcc |
|---|---:|---:|---:|
| 2013 | 112 | .4001 | .3908 |
| 2015 | 57 | .1946 | .2495 |
| 2016 | 153 | .5384 | .5826 |
| 2018 | 162 | .3262 | .3337 |
| 2019 | 163 | .4126 | .4250 |
| 2020 | 158 | .5081 | .5045 |

| Métrica | Q1 só | **Q1 + R** |
|---|---:|---:|
| **pooledL** (BAcc nas 805 linhas) | .3828 | **.4040** |
| **min5** (média − 0.5·sd por ano, classes n≥5) | .3556 | **.3903** |
| BAcc 2020 | .5081 | .5045 |
| **pooledL com máscara** | .3799 | **.4049** |
| Recalls pooled c0/c1/c2/c3 | .460/.293/.196/.582 | **.466/.317/.210/.623** |

- Matriz de confusão pooled (seed 0) — linhas verdadeiro, colunas previsto (0..3):
  `[[237,119,76,70],[11,13,7,10],[39,21,25,39],[12,17,23,86]]`.
- **Ganho do R**: +.0212 pooledL (IC95 [+.0042, +.0412]) e +.0347 min5 (IC95 [−.0066, +.0652])
  face à Q1 de 90 features. Ao longo das rondas e descontando o viés de selecção, a estimativa
  realista do ganho situa-se entre **+.010 e +.017**, com IC a incluir 0 em várias comparações; o
  teste 2021–2023 é a única avaliação externa.

## 3.1 Tuning por CV aninhada dos hiperparâmetros (ronda II3)

Pedido: todos os hiperparâmetros numéricos do modelo final que estavam fixos da exploração nos
mesmos 6 anos passaram a ser escolhidos por CV aninhada. Plano, inventário fixed-vs-CV e grelhas
fechadas (fixadas antes de medir) em `_explora_m/ronda_II3/PLANO.md`; resultados completos em
`_explora_m/ronda_II3/resultados_nested.json` e `RELATORIO.md` dessa ronda.

- **Inventário**: L1 C, balanced, w2020, aug cell/block/copies, ordinal_smooth, drop_years,
  adv_filter strength/C/labels, bag K; N1 alpha/K/nº folds OOF; R C/offset gamma/âmbito; pesos de
  mistura w_N1/w_R. Estrutura fixa (não afinada): 90 features, arquitectura Q1+R, argmax directo,
  mediana/z-score estimados só no treino, sem Pipeline/imputers/selectors/calibração.
- **Grelhas**: C_L1 {.001,.002,.005,.01,.02,.05}; balanced {T,F}; w2020 {1,1.5,2};
  aug {off,(.10,.15),(.15,.20),(.20,.30)}; copies {1,2}; smooth {0,.05,.10};
  drop_years {[],[2014,2015,2017]}; adv strength {0,1.5,2.25,3.5}, C {.1,.5,2}, labels
  {all,recent2,latest}; K_L1 {5,10}; alpha_N1 {10,30,100,300,1000}; K_N1 {5,10}; nfold_N1 {2,4};
  C_R {.5,1,2,5,10,25}; gamma_R {0,.5,1,1.5}; r_scope {all,q1}; w_N1 e w_R {0,.25,.5,.75,1}.
- **Protocolo**: por fold externo LOYO6, busca coordenada (2 passagens, ordem fixa das 19
  dimensões) em CV interna leave-one-year-out sobre os outros 5 anos positivos; métrica pooled BAcc
  interna com desempate por min5; série de seeds start=0 na selecção; o ano externo nunca entra.
  Avaliação externa nas 3 séries de seeds (0/10/20), IC95 bootstrap por blocos W2 (2000 réplicas).

### Parâmetros escolhidos por fold externo

| fold | inner pooled/min5 | C_L1 | w2020 | aug | smooth | adv (s,C,labels) | K_L1 | N1 (a,K,folds) | C_R | gamma_R | R scope | w_N1 | w_R |
|---|---:|---:|---:|---|---:|---|---:|---|---:|---:|---|---:|---:|
| 2013 | .4621/.4874 | .002 | 1.0 | off | 0 | (3.5,.1,all) | 10 | (300,10,4) | 10 | 1.0 | q1 | .5 | 1.0 |
| 2015 | .4602/.4760 | .002 | 1.0 | off | .05 | (3.5,2.0,all) | 10 | (100,10,4) | 5 | .5 | all | .5 | .5 |
| 2016 | .4387/.4522 | .002 | 1.0 | .20/.30 | .10 | (3.5,2.0,all) | 5 | (10,10,4) | 5 | 0 | all | .5 | .5 |
| 2018 | .4376/.4156 | .001 | 1.0 | off | .05 | (2.25,.5,all) | 10 | (100,10,4) | 1 | 1.0 | q1 | .5 | 1.0 |
| 2019 | .4854/.4041 | .001 | 2.0 | .15/.20 | .10 | (3.5,2.0,all) | 10 | (100,5,2) | 5 | 1.0 | q1 | 1.0 | .75 |
| 2020 | .4932/.4684 | .001 | 1.5 | .15/.20 | .05 | (3.5,2.0,latest) | 10 | (100,10,4) | 10 | 1.0 | all | .5 | .5 |

`balanced=True`, `aug_copies=1` e `drop_years=[2014,2015,2017]` em todos os folds.

### Resultado aninhado vs base (LOYO6, 805 linhas, 3 séries de seeds)

| versão | pooledL | min5 | 2020 | máscara | recalls c0/c1/c2/c3 | ΔpooledL [IC95] | Δmin5 [IC95] |
|---|---:|---:|---:|---:|---|---|---|
| base Q1+R (fixa da exploração) | .4040 | .3903 | .5045 | .4049 | .466/.317/.210/.623 | — | — |
| **aninhada** | **.4408** | **.4667** | **.4751** | **.4342** | **.517/.244/.306/.696** | **+.0368 [+.0010,+.0635]** | **+.0764 [+.0046,+.1124]** |

- Veredicto: **PASSA** a regra pré-fixada (ΔpooledL≥.01 e Δmin5≥.01; ambos IC95 excluem 0 a favor;
  queda 2020 .0294≤.03; nenhum recall<.15 — mínimo .244; máscara .4342 ≥ .4049) → **adoptada**.
- BAcc por ano aninhada: 2013 .423, 2015 .289, 2016 .404, 2018 .401, 2019 .413, 2020 .475
  (2016 cai face à base .583; 2020 fica perto do limite de queda).
- 2014/2017 fora do treino (params finais escolhidos por CV interna nos 6 anos positivos): 2014
  acerto c0 .393 / falsos alarmes .607 (base .429/.571); 2017 .408/.592 (base .339/.661).
- Parâmetros finais (CV interna sobre os 6 anos positivos, nunca pelo fold externo): C_L1=.002,
  balanced=True, w2020=1.0, aug off (cell=block=0), ordinal_smooth=.05,
  drop_years=[2014,2015,2017], adv strength=3.5/C=2.0/labels=all, K_L1=10, alpha_N1=100,
  K_N1=10, nfold_N1=4, C_R=5, gamma_R=.5 (offset `−0.5·log3`), r_scope=all, w_N1=.5, w_R=.5.
- `training_code/train.py` actualizado e retreinado do zero: 2 corridas → mesmo md5
  `11ffec382c85842f718196129713bbed` (antes `ff7d227ca1719754b05a756e4bdd63d8`); previsões
  compatíveis com o pipeline aninhado (diff 0). Validadores oficiais PASS; pasta+ZIP validados.

## 4. Rondas e hipóteses testadas/rejeitadas

Todas foram medidas na mesma validação (LOYO6, 805 linhas, 3 séries) com uma única versão fixada
antes de medir. Nenhuma venceu a regra de adopção: ΔpooledL≥.01 **e** Δmin5≥.01, ≥1 IC95 exclui 0 a
favor, queda 2020≤.03, nenhum recall<.15, máscara≥base. Inventário e plano completos em
`_explora_m/ronda_II2/{INVENTARIO.md,PLANO.md}`.

### Rondas anteriores (resumo; todas rejeitadas)

- **HH1/HH1b** incertezas dos grupos (U1–U3, V1–V4): perdem pooledL e min5.
- **HH2/HH3d** ablação de features: rácios fora e `CHL_uncertainty` fora → **90 features**.
- **HH3** blocos de satélite/SST/UI/cluster/estações: manter last+age, one-hot cluster e 4 harmónicos.
- **HH4/HH6** `drop_years`: treinar em todos os anos piora (pooledL .3387 vs .3828); manter
  `[2014,2015,2017]`.
- **HH5** `aug_mask`: efeito não demonstrado; mantido por precaução à máscara.
- **HH7** peso de N1 na mistura: manter w=0.5 (0.25 sem significância).
- **Y1/Y2/AB1** rótulo de outra zona e pesos 1/√n: AB1 sobe pooledL .4204 mas falha min5 (.3968) e IC.
- **Y3** regressão por intervalos: falha (recall classe 2 ≈0).
- **Y4** two-stage 0 vs resto + 2 vs 3: falha (pooledL .3318).
- **Y5/Y6** binária classe 3: Y6 (R) é o único que passa; receita adoptada.
- **Z1/Z2/Z3/X/W1/W2/AA1–AA3/BB1–BB3/CC1–CC2/DD1/EE1/FF1/GG1–GG2**: blocos satélite/UI/SST,
  especialistas por padrão de falta, thresholds/offsets, harmónicos, 2014/2017 no treino,
  subamostragem de classe 0, janelas/máscaras em sequência, variantes de R (UI/SST, SVM, GB, MLP,
  vizinhos, pesos por episódio), OVR, gate 0vs{1,2}, confiança/cobertura, todos falharam a regra.

### Ronda II1 (base Q1+R .4040/.3903/2020 .5045/máscara .4049)

| modelo | pooledL | min5 | 2020 | recalls c0..c3 | máscara | ΔpooledL [IC95] | veredicto |
|---|---:|---:|---:|---|---:|---|---|
| A calmo vs activo | .3867 | .3969 | .4627 | .513/.211/.199/.623 | .3884 | −.0173 [−.0423,+.0127] | FALHA |
| B 2 vs 3 | .4105 | .3890 | .5037 | .481/.317/.172/.672 | .4067 | +.0065 [−.0087,+.0226] | FALHA |
| A+B | .3894 | .3903 | .4619 | .517/.211/.169/.659 | .3871 | −.0147 [−.0413,+.0164] | FALHA |

A II1 deixou escrita a hipótese criativa da **memória de afloramento** (testada como H1 abaixo).

### Ronda II2 (inventário de todas as propostas por testar; lista fechada de 10)

| id | hipótese | pooledL | min5 | 2020 | máscara | ΔpooledL [IC95] | veredicto |
|---|---|---:|---:|---:|---:|---|---|
| H1 | Memória de afloramento (UI>p90 por zona + acumulação decaída 14d), ramo P0 | .3889 | .3996 | .4565 | .3837 | −.0151 [−.0448,+.0168] | FALHA |
| H2 | N5 raw 46 lags (C=.001) | .3539 | .3845 | .4128 | .3604 | −.0501 [−.0837,−.0005] | FALHA |
| H3 | M6 resíduos PFT vs CHL/SST/estação | .3929 | .3826 | .4748 | .3855 | −.0111 [−.0334,+.0043] | FALHA |
| H4 | M7 carga térmica SST/CHL | .3736 | .3762 | .4389 | .3763 | −.0304 [−.0577,−.0039] | FALHA |
| H5 | M8 especialista PN>0 | .3767 | .3991 | .4313 | .3895 | −.0273 [−.0690,+.0192] | FALHA |
| H6 | M9 bases suaves dos lags (6 bases, replace) | .3848 | .3857 | .4626 | .3497 | −.0192 [−.0404,+.0081] | FALHA |
| H7 | R com KMeans(k=4) one-hot | .4044 | .3893 | .4990 | .4003 | +.0004 [−.0086,+.0089] | FALHA |
| H8 | R com pesos por episódio (1/n) | .3964 | .4044 | .4674 | .4034 | −.0076 [−.0250,+.0146] | FALHA |
| H9 | correcção de prior empírico no Q1+R | .3157 | .3011 | .3387 | .3125 | −.0883 [−.1272,−.0459] | FALHA |
| H10 | ensemble Q1 + LDA (mesmas 90 features) | .3617 | .3601 | .4450 | .3472 | −.0423 [−.0753,+.0001] | FALHA |

Nenhuma passou → paragem, sem variantes. 2014/2017 (fora do treino) mantêm falsos alarmes
57.1%/66.1% no modelo base; H1 não melhorou 2014 (.381 vs .429) e subiu 2017 (.414 vs .339).

## 5. Análise de falhas e piso de erro

_(Análise da base pré-aninhada feita na II2; os números abaixo são desse diagnóstico. No modelo final aninhado os recalls pooled sobem para .517/.244/.306/.696.)_

- **Confusão**: classe 0 recall .472 (237/502), classe 1 .317 (13/41), classe 2 **.210** (26/124),
  classe 3 .623 (86/138). A classe 2 é o maior problema: distribui-se por 0 (39), 1 (21), 2 (25),
  3 (39). A classe 0 gera 119 falsos alarmes como classe 1 e 76 como classe 2.
- **Por ano**: pior 2015 (BAcc .241; tem 29 c2 e 27 c3, sem classe 0), 2018 (.325), 2019 (.424),
  2013 (.391), 2016 (.583), 2020 (.507). Por zona: 0 .374, 1 .200 (n=11), 2 .306, 4 .334, 5 .400.
  Por estação: DJF .279, MAM .435, JJA .298, SON .372 — o verão concentra c2/c3 e é o mais difícil.
- **Faltas**: padrão completo (122 linhas) BAcc .454, só-CHL (307) .400, sem satélite (373) .389;
  a BAcc não cai com a fracção de falta (Spearman +.16 com acerto; quartil mais mascarado Q4 acerta
  mais a classe 0 mas tem BAcc .354). O modelo é razoavelmente robusto a faltas.
- **Episódios**: 62% das linhas positivas têm repetição no mesmo episódio; episódios de 1 linha têm
  pior acerto (.260) que primeiras (.338), intermédias (.488) e últimas (.446).
- **Confiança/calibração**: ECE .056 (seed 0), max-p médio .443 (modelo incerto). Bins de confiança
  >0.5 têm acerto 69–100%, mas BAcc menor em alguns (a confiança segue a probabilidade, não a BAcc).
- **Sobreposição/label noise**: 287 pares no mesmo dia e zonas diferentes, concordância de rótulo
  64.8% (101 conflitos); entre 163 linhas que partilham os valores de dia 0 (SST/UI/CHL arredondados
  a 0.1) há 110 pares, concordância **47.3%** e 41 grupos com conflito; o vizinho mais próximo no
  espaço de features tem o mesmo rótulo em 57.8% dos casos e mediana de distância 5.98; 82.6% das
  linhas têm ≥1 vizinho dos 5 mais próximos com rótulo diferente.
- **Chão realista**: "zero previsões erradas" não é possível. Com 55% de erros OOF, tectos com
  informação extra (outra zona no mesmo dia: BAcc .469 em 71% das linhas; moda mês-ano-zona: BAcc
  .429; kNN descritivo 3/5/15: BAcc .351/.311/.312), o tecto de BAcc realista destes dados é
  ~**.43–.50**. Os erros são sobretudo estruturais (classe 2 ambígua entre 0/3, classe 1 rara e
  localizada, sobreposição de rótulos); nenhum mecanismo forte emergiu para novas features além das
  já testadas, por isso não se abriram hipóteses novas após a Fase B.

## 6. Decisão de treino final (dados certos)

Testado em LOYO6 e 2014/2017, sem in-sample:

| alteração | pooledL | min5 | máscara | Δ pooledL vs base [IC95] | decisão |
|---|---:|---:|---:|---|---|
| Q1 treinado em todos os anos (`drop_years=[]`) | .3605 | .3679 | .3731 | −.0436 [−.0794,+.0209] | **pior; manter `[2014,2015,2017]`** |
| R só nos mesmos anos do Q1 (exclui 2014/15/17) | .4093 | .3986 | .4132 | +.0052 [−.0039,+.0151] | ganho <.01 e IC inclui 0; manter R em todos os anos |
| média das 3 séries de seeds (bagging) | .4076 | .3972 | .4044 | +.0041 vs seed0 [−.0009,+.0107] | ganho pequeno, não seguro; manter receita |

**Escolha final (após a CV aninhada da ronda II3)**: Q1 com `drop_years=[2014,2015,2017]`
(748 linhas), 90 features, L1 bag10 (C=.002, adv 3.5/C=2.0, aug off) + N1 K=10 (alpha=100);
R nas 563 linhas com `CHL_lag0` de todos os anos (C=5, offset −0.5·log3); mistura 50/50 em logit
de P3. Sem Pipeline, imputers, selectors nem objetos de calibração. `train.py` reproduz o
`model.pkl` do zero (2 corridas → md5 `11ffec382c85842f718196129713bbed`).

## 7. Notebooks e figuras

Em `training_code/notebooks/` (executados com `nbconvert`, 0 erros; figuras Okabe-Ito a 200 dpi em
`notebooks/figures/`; números em `notebooks/reference_numbers.json`):

1. `01_eda.ipynb` — classes por ano/mês/zona, sazonalidade, episódios.
2. `02_lags_faltas_e_transformacoes.ipynb` — faltas por variável, alinhamento de lags, log, 90 features.
3. `03_validacao_e_baselines.ipynb` — LOYO6, métricas, piso de ruído, Q1 vs Q1+R, confusão.
4. `04_modelos_Q1_N1_R.ipynb` — L1/N1/R com parâmetros aninhados, resultado aninhado, matriz de
   confusão, hipóteses II1/II2 e rodas anteriores.
5. `05_2020_e_final.ipynb` — BAcc por ano aninhada, 2014/2017, decisão de treino/hiperparâmetros
   finais por CV aninhada, md5/predict.

## 7.1 Segundo modelo (padrão de duas famílias)

- **Principal (conta para avaliação)**: `best_model/model.pkl` = Q1+R II3 (md5
  `11ffec382c85842f718196129713bbed`), carregado por `best_model/my_model.py`/`utils.py`.
- **Segundo modelo**: `best_model/model_extra_trees_colega.pkl` = Extra Trees final configurado
  pelo colega (commit `56fe652`, re-serializado em scikit-learn 1.6.1 com previsões idênticas, md5 `7da6b744ff02c6567fe68c98813fe365`), com
  `best_model/utils_colega.py` e `training_code/train_colega.py`; fica na pasta mas não é
  carregado por `my_model.py`. Segue o padrão de `part1/submission.zip` (`model.pkl` principal +
  `model_ridge.pkl` segundo modelo); o grader chama `load_model(best_model/model.pkl)`.

## 8. Declarações

`declarations/` contém os 3 PDFs válidos (`group_declaration_of_honor.pdf`,
`student_1_ai_declaration.pdf`, `student_2_ai_declaration.pdf`). A ordem dos nomes coincide com o
grupo: o grupo lista Edgar Alexandre Piazentim Ferreira da Mota e Sousa (ist1116214) primeiro e
Pedro António Salazar Leite (ist1106812) segundo; `student_1` tem o nome de Edgar. O `student_2`
continua o formulário por preencher (não foi inventado conteúdo pessoal).

## 9. Reprodutibilidade e validação

- `validate_submission_2.py task2 data/classification_task2_train.csv` → **PASS** (exit 0).
- `check_submission.py 2 task2 data/classification_task2_train.csv` → **PASS** (exit 0; 39 linhas
  verificadas, 39 com faltas, labels `{0: 24, 1: 3, 2: 6, 3: 6}`).
- `train.py` do zero em cópia temporária (2 corridas) → md5 `11ffec382c85842f718196129713bbed`
  em ambas, igual à entrega; 748 linhas no Q1 final, 563 no R, 90 features, previsões compatíveis
  com o pipeline aninhado (diff 0).
- Checklist de defeitos: PASS em md5, `predict` shape (1,) finito e classe válida, input
  preservado, todas as medições em falta + zona desconhecida, só colunas lag0, determinismo,
  artefacto sem objetos proibidos, 90 features sem nomes de alvo/ano, 748/563 linhas, ausência de
  dados Task 1, alinhamento temporal dos lags (1301 pares SST, 0 diferenças), estado finito.
- Notebooks 01–05 re-executados por ordem com `nbconvert` (0 erros, 0 stderr), outputs guardados
  e figuras em `notebooks/figures/`; `reference_numbers.json` é a fonte dos números.
- Submissão: `part2/submission_task2.zip` com raiz exactamente `best_model/`, `training_code/`,
  `declarations/` (26 ficheiros, sem `__pycache__`); validado também após extrair para temp, onde
  `train.py` reproduz o mesmo md5.

## 10. Limitações

1. Viés de selecção residual: a CV aninhada escolhe hiperparâmetros sem ver o ano externo, mas os
   mesmos 6 anos servem de base e de teste; o teste 2021–2023 não é observado.
2. Classe 1 rara (41 linhas, 35 em 2020; recall .244) e classe 2 fraca (.306); 2015 é um ano
   atípico (sem classe 0); 2016 cai face à base (.583→.404) e 2020 fica perto do limite de queda.
3. A II4 testou variantes de robustez (selecção multi-série, média top-k, critério do pior ano,
   ratios/unc na grelha) e nenhuma passou a regra pré-fixada; mantém-se a II3.
4. 2014/2017 são só classe 0 (diagnóstico de falsos alarmes), com falsos alarmes .607/.592.
5. Interface `predict`: devolve `shape (1,)` por chamada (uma data/linha); passado um lote devolve
   só a primeira linha.
6. O `student_2_ai_declaration.pdf` contém o formulário template sem nome (não preenchido aqui).
