# Task 2 — treino, modelo e notebooks

Entrega final: **Q1 + R** com hiperparâmetros escolhidos por CV aninhada (ronda II3),
`best_model/model.pkl` md5 `11ffec382c85842f718196129713bbed` (determinístico).

- `train.py`: treina o modelo final a partir de `part2/data/classification_task2_train.csv`
  e grava `best_model/model.pkl`; reproduz o md5 acima do zero.
- `common.py`: leitura e ordenação dos dados, filtro de anos (`drop_years`), máscara de
  faltas, pesos balanced/w2020, filtro adversarial de anos e ajuste dos membros L1.
- `best_model/utils.py`: construção explícita das 90 features (médias NaN-aware por janelas,
  último valor + idade, tendências, SST/UI, harmónicos, one-hot de zona, indicadores de janela
  vazia), mediana/z-score estimados só no treino, ramo R e mistura final Q1+R.
- `best_model/my_model.py`: `load_model(path)` e `predict(model, day_and_lag_features_df)` →
  NumPy array finito de shape `(1,)` com a classe PN em `{0,1,2,3}` para uma linha; carrega
  apenas `best_model/model.pkl` (modelo principal que conta para avaliação).
- **Segundo modelo**: `best_model/model_extra_trees_colega.pkl` (Extra Trees final do colega,
  commit `56fe652`, re-serializado em scikit-learn 1.6.1, md5 `7da6b744ff02c6567fe68c98813fe365`), com `best_model/utils_colega.py`
  para o carregar/prever à parte (`predict_classes`) e `training_code/train_colega.py`; não é
  referenciado por `my_model.py`, pelo que não afecta a avaliação do principal.
- `notebooks/`: 5 notebooks executados (EDA, lags/faltas/transformações, validação/baselines,
  modelos Q1/N1/R com avaliação aninhada, 2020/2014/2017 e treino final), figuras em
  `notebooks/figures/` e números de referência em `notebooks/reference_numbers.json`.
- Sem `Pipeline`, `ColumnTransformer`, imputers, selectors nem objetos de calibração.

## Correr (a partir de `part2/`)

```bash
../.venv/bin/python validate_submission_2.py task2 data/classification_task2_train.csv
../.venv/bin/python check_submission.py 2 task2 data/classification_task2_train.csv
../.venv/bin/python task2/training_code/train.py
```

Para re-executar os notebooks por ordem (a partir de `task2/training_code/notebooks/`):

```bash
for nb in 01_eda.ipynb 02_lags_faltas_e_transformacoes.ipynb 03_validacao_e_baselines.ipynb \
          04_modelos_Q1_N1_R.ipynb 05_2020_e_final.ipynb; do
  ../../../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace "$nb"
done
```
