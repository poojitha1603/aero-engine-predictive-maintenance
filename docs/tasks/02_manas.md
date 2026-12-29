# MANAS - Deep-learning model owner

**You own:** `src/models/` (baseline LSTM, multibranch LSTM with attention, training script, fused-vector export).
**Your promise to the team:** baseline results on **day 9**, a trained multibranch model and the exported fused vectors on **day 20** (hand-off H5 - the most important hand-off of the project).
Read first: `docs/PROJECT_CONTEXT.md` (sections 3-5), `docs/INTERFACES.md`, `docs/GIT_WORKFLOW.md`.

What your model does in one sentence: it reads a window `[30 cycles x 15 sensors]`, runs 4 LSTMs (one per sensor group), lets attention decide how much each group counts, and outputs
`y_hat` (a temporary RUL guess), the fused vector `z` (64 numbers) and the 4 attention weights `alpha`. Jayanth's XGBoost later uses `z` to make the final RUL.

---------------------------------------------------------------------------------------------------

## M1 - Setup, learn, and test the shapes on random data  (day 1-4)  (no need to wait for the data)

1. Do the setup from the README (venv, `pip install -r requirements.txt`, `python tests/test_config.py`). Check TensorFlow: `python -c "import tensorflow as tf; print(tf.__version__)"`.
2. Learn just enough (about 1 day):
   * LSTM: "Understanding LSTM Networks" by Christopher Olah (https://colah.github.io/posts/2015-08-Understanding-LSTMs/). Know what the hidden state, cell state and the three gates do (formulas in PROJECT_CONTEXT section 5).
   * Keras Functional API (https://keras.io/guides/functional_api/): models with one input and several outputs.
   * Words to know: epoch, batch, loss (MSE), overfitting, early stopping, train/validation split.
3. Create `build_baseline` and `build_multibranch` (stubs in `src/models/`) and test them with random numbers:
   ```python
   X = np.random.rand(8, 30, 15).astype("float32")
   y_hat, z, alpha = build_multibranch().predict(X)
   assert y_hat.shape == (8, 1) and z.shape == (8, 64) and alpha.shape == (8, 4)
   assert np.allclose(alpha.sum(axis=1), 1, atol=1e-5)
   ```
4. **Keras tips (these save days):**
   * Slice the 4 branches INSIDE the model with a small custom layer (slices come from `config.BRANCH_SLICES`: temperature `0:3`, pressure `3:6`, speed `6:10`, other `10:15`).
     Do not use `Lambda` layers: they often fail when the model is saved/loaded. Use a class with `@keras.utils.register_keras_serializable(package="fyp")` and a `get_config` method:
     ```python
     @keras.utils.register_keras_serializable(package="fyp")
     class SliceFeatures(layers.Layer):
         def __init__(self, start, end, **kw): super().__init__(**kw); self.start, self.end = start, end
         def call(self, x): return x[:, :, self.start:self.end]
         def get_config(self): c = super().get_config(); c.update(start=self.start, end=self.end); return c
     ```
   * Do the attention in one more custom layer `BranchAttention` that takes the list `[h1, h2, h3, h4]`: `H = tf.stack(hs, axis=1)` (shape `[N,4,64]`), `e = Dense(1)(H)` (ONE Dense shared by all branches), `a = tf.nn.softmax(e, axis=1)`, `z = tf.reduce_sum(a * H, axis=1)`, return `z` and `tf.squeeze(a, -1)`.
     For the ablation `use_attention=False`: `a = tf.ones_like(H[:, :, :1]) / 4`.
   * **Two models, shared layers:** `build_multibranch` returns the 3-output model `[y_hat, z, alpha]` (this is what we save and others use). For training, make `train_model = keras.Model(model.input, model.outputs[0])`, compile it with MSE and fit it.
     Because the layers are shared, training `train_model` also trains `model`. This avoids all problems with losses on outputs that have no label.
   * Set seeds: `keras.utils.set_random_seed(config.SEED)` at the start of every script.
5. Print `model.summary()`. **Check:** the four LSTM layers have 17,408 / 17,408 / 17,664 / 17,920 parameters (formula `4*64*(inputs+64+1)`) - 70,400 in total.

**Done when:** both builders pass the random-data test and the parameter check. PR reviewer: Poojitha.

---------------------------------------------------------------------------------------------------

## M2 - Baseline single-branch LSTM  (day 6-9)  (needs H2 from Poojitha)

Branch: `feat/manas-baseline`.
1. Load `data/processed/train_windows.npz` (`X, y, unit`) and `split.json`; training windows = units in `train_units`, validation windows = units in `val_units` (split by ENGINE, never by window).
2. `build_baseline`: `Input(30,15) -> LSTM(64) -> LayerNormalization -> Dropout(0.2) -> Dense(1)`; Adam `config.LEARNING_RATE`, loss `mse`.
3. `src/models/train.py --model baseline`: callbacks `EarlyStopping(monitor="val_loss", patience=config.PATIENCE, restore_best_weights=True)`, `ReduceLROnPlateau(factor=0.5, patience=3)`, `CSVLogger("outputs/baseline_history.csv")`.
   Batch size `config.BATCH_SIZE`, `epochs=config.MAX_EPOCHS`. Save `models/baseline.keras`.
4. Evaluate with Jayanth's `metrics` (after his J1, day 3): RMSE/MAE on the validation windows and on the 100 test windows (`y_pred = np.clip(pred, 0, 125)` against `y_true`). Write the numbers into `outputs/baseline_metrics.json`.
5. Sanity: published LSTM-type models on FD001 reach roughly 12-20 cycles RMSE. If yours is above about 40, something is wrong (check: scaled data in [0,1]? labels capped? right sensor order? windows from different engines mixed?). Do not tune yet; just record the honest number.

**Done when:** `models/baseline.keras`, `outputs/baseline_history.csv`, `outputs/baseline_metrics.json` exist; tell Jayanth (he needs the baseline for the comparison table).

---------------------------------------------------------------------------------------------------

## M3 - Multibranch LSTM with attention, version 1  (day 9-15)

Branch: `feat/manas-multibranch`.
1. Build the model as described in M1: for each branch `SliceFeatures -> LSTM(64) -> LayerNormalization -> Dropout(0.2)` (take the last hidden state, `return_sequences=False`) gives `h_k`; `BranchAttention` gives `z` (64) and `alpha` (4); `y_hat = Dense(1)(z)`.
   Name the outputs `y_hat`, `z`, `alpha` with `layers.Identity(name=...)` or by naming the last layers.
2. `src/models/train.py --model multibranch` (same callbacks as M2). Save `models/multibranch.keras` and `outputs/multibranch_history.csv`.
3. Checks while it trains: the loss goes down; after training `alpha` sums to 1; no NaN anywhere. Also load the saved file in a NEW Python session (`keras.models.load_model("models/multibranch.keras")` after `import src.models.multibranch`) and confirm the predictions are identical - this proves saving/loading works (Poojitha's `Predictor` depends on it).
4. Compare with the baseline on the same validation windows and the same test windows. Write both numbers in the group chat. It is fine if the multibranch model is not better yet - tune it in M4. It is NOT fine to hide the result.

**Done when:** a trained model loads in a fresh session and outputs the three arrays.

---------------------------------------------------------------------------------------------------

## M4 - Tune, finalise and EXPORT  (day 16-20)  >>> hand-off H5 <<<

1. Tuning budget: **at most 6 runs**, changing one thing at a time: dropout (0.1 / 0.2 / 0.3), learning rate (1e-3 / 5e-4), batch size (64 / 128). Log every run in `outputs/tuning_log.csv` (`run_id, change, best_epoch, val_rmse`).
   **Choose by validation RMSE only. Never look at the test result to choose a setting** (that would be cheating and would make the report dishonest).
2. Train the final model once, save it, copy the best settings into `src/config.py` through a PR to Poojitha (tell the group).
3. `extract_fused(model, X)` -> `(Z [N,64], alpha [N,4])`. `src/models/export_fused.py` writes `data/processed/fused_train.npz`, `fused_val.npz`, `fused_test.npz` with keys `Z, alpha, y, unit`.
   Checks inside the script (assert): no NaN, `alpha.sum(1) ~ 1`, `N` equals the number of windows in the source file.
4. Share the files (Google Drive; they are not in git) and the model file with Jayanth and Poojitha. Announce **H5**.
5. Make a training curve plot `outputs/plots/training_curve.png` (loss and validation loss against epoch).

**Done when:** Jayanth confirms he can train XGBoost from your files.

---------------------------------------------------------------------------------------------------

## M5 - Ablation runs that need a new network  (day 28-33)  (needs P4 options)

Each variant is trained with the SAME seed and settings as the final model, then exported with `export_fused` into `data/processed/variants/<name>/` and the model saved as `models/variants/<name>.keras`. Jayanth then runs XGBoost on each and fills the table.

| Variant | How |
|---|---|
| 2. No attention | `build_multibranch(use_attention=False)` (alpha fixed to 0.25) |
| 3. No branching | the baseline architecture with LayerNorm (all 15 sensors in one LSTM) |
| 6. Without P15 | dataset from `python -m src.data.build_dataset --drop-sensor P15 --out data/processed/no_p15`; model with `n_features=14` |
| 7. No outlier removal | train on the `v1` dataset (no flagged windows removed) if the main model used v2 (or the opposite) |
| 8. No RUL cap | dataset from `--no-cap --out data/processed/no_cap`; remember the test labels stay uncapped |

Write `outputs/tables/ablation_network_variants.csv`: `variant, best_epoch, val_rmse, test_rmse (dense output)`. Never retune a variant on the test set.

---------------------------------------------------------------------------------------------------

## M6 - Report sections  (day 34-38)

Write in the same simple style as `docs/report/Project_Report_Text.txt`: **6.3** (model, formulas, parameter table), **6.4** (attention), **8.3** (training record: Table 8.5 with real epoch numbers, best epoch, training time, number of outlier windows, the training curve figure).
Update Table 8.1 with the settings you really used. Send the text to Poojitha.

---------------------------------------------------------------------------------------------------

## Using an LLM for your tasks
Paste: `AGENTS.md`, `docs/PROJECT_CONTEXT.md` sections 3-5, the exact output contract above (3 outputs, shapes), and your error message. Ask for ONE layer or ONE script at a time and ask for a shape test.
**Common mistakes:** a Lambda layer that breaks saving; training on windows of validation engines (split by unit!); forgetting to import the custom layers before `load_model`; choosing hyper-parameters by the test result;
changing the output order of the model (the others rely on `[y_hat, z, alpha]`); hard-coding the number of windows.
