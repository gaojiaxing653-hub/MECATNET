# MECAT-Net: Installation, Dependencies, and Reproduction Guide

This repository contains the notebook implementation used for the MECAT-Net study on single-lead ECG arrhythmia classification.

## 1. Overview

The shared code is centered on the notebook `MECATNET_v1.4.ipynb`. The notebook implements:

- loading preprocessed MIT-BIH heartbeat data from pickle files;
- a multi-branch 1D CNN front-end;
- channel attention recalibration;
- a lightweight Transformer encoder;
- focal-loss-based supervised training;
- checkpointing and TensorBoard logging;
- classification-report evaluation on the test split.

According to the manuscript, the reported MECAT-Net experiments use:

- fixed-length single-lead ECG segments of 300 samples;
- Adam optimizer + focal loss;
- batch size = 128;
- maximum training epochs = 60;
- TensorBoard logging and model checkpointing.

**Important note on the shared notebook:** the current uploaded notebook trains for **5 epochs** in the published cell, not 60. To align the run with the manuscript-reported setting, change `epochs=5` to `epochs=60` in the training cell before running. The notebook also uses checkpointing out of the box; if you want the code to match the manuscript text more closely, you may additionally add a `ReduceLROnPlateau` callback.

## 2. Repository contents

Recommended repository structure:

```text
.
├── README_MECAT-Net.md
├── requirements.txt
├── MECATNET_v1.4.ipynb
├── data/
│   ├── MITBIHtrain_data_SMOTE.pkl
│   └── MITBIHtest_data.pkl
└── logs/
```

If your data are stored somewhere else, update the paths in the notebook accordingly.

## 3. Installation

### Option A. Create a virtual environment with `venv`

```bash
python -m venv .venv
```

Activate it:

- **Windows (PowerShell)**
  ```bash
  .venv\Scripts\Activate.ps1
  ```

- **Windows (cmd)**
  ```bash
  .venv\Scripts\activate.bat
  ```

- **Linux / macOS**
  ```bash
  source .venv/bin/activate
  ```

Install dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Option B. Using Conda

```bash
conda create -n mecatnet python=3.10 -y
conda activate mecatnet
pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Dependencies

The implementation is based on Python and the following packages imported in the notebook:

- TensorFlow / Keras
- NumPy
- pandas
- scikit-learn
- matplotlib
- seaborn
- PyWavelets (`pywt`)
- Jupyter Notebook / JupyterLab

The manuscript also mentions `imbalanced-learn` for data resampling. The shared notebook expects already prepared pickle files, so `imbalanced-learn` is only required if you want to regenerate the resampled training set yourself.

## 5. Data preparation

The current notebook expects two pickle files:

- `MITBIHtrain_data_SMOTE.pkl`
- `MITBIHtest_data.pkl`

Each file is expected to contain either:

1. a pandas DataFrame whose **last column is the label** and the first 300 columns are ECG samples; or
2. a dictionary containing feature and label arrays; or
3. a tuple/list of `(X, y)`.

The notebook reshapes data to `(N, 300, 1)` and uses integer class labels.

### Expected label mapping

The code assumes the 5-class MIT-BIH setting:

- `0`: N
- `1`: S
- `2`: V
- `3`: F
- `4`: Q

## 6. Running the notebook

Launch Jupyter:

```bash
jupyter notebook
```

Then open:

```text
MECATNET_v1.4.ipynb
```

Run the cells in order.

## 7. Reproduction of the reported experiments

### 7.1 Core experimental setting from the manuscript

To reproduce the manuscript-reported MECAT-Net training setting as closely as possible, use the following configuration:

- input length: `300`
- number of channels: `1`
- fused embedding dimension (`d_model`): `128`
- number of attention heads: `4`
- feed-forward dimension (`dff`): `128`
- dropout rate: `0.2`
- optimizer: `Adam`
- loss: sparse categorical focal loss
- focal-loss gamma: `2.0`
- class weights (`alpha`): `[1.0, 1.3, 1.1, 2.0, 1.0]`
- batch size: `128`
- validation split: `0.15`
- maximum epochs: `60`

### 7.2 Required code edits before training

In the provided notebook:

1. Set your data directory.
   Example in the notebook:

   ```python
   DATA_DIR = r"D:\ECG"
   ```

   Replace this with your local path, for example:

   ```python
   DATA_DIR = r"./data"
   ```

2. Update the training epochs from `5` to `60`:

   ```python
   history = model.fit(
       X_train, Y_train,
       epochs=60,
       batch_size=128,
       validation_split=ratio,
       callbacks=callback_list,
       verbose=1
   )
   ```

3. (Recommended for closer alignment with the manuscript) add a learning-rate scheduler callback:

   ```python
   reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
       monitor='val_loss',
       factor=0.5,
       patience=5,
       verbose=1
   )
   callback_list = [tensorboard_callback, model_checkpoint_callback, reduce_lr]
   ```

4. (Optional) fix random seeds for more reproducible runs:

   ```python
   import os, random, numpy as np, tensorflow as tf
   seed = 42
   os.environ["PYTHONHASHSEED"] = str(seed)
   random.seed(seed)
   np.random.seed(seed)
   tf.random.set_seed(seed)
   ```

### 7.3 Architecture summary

The notebook builds MECAT-Net as follows:

1. **Three parallel 1D convolution branches** with kernel sizes:
   - branch 1: `[15, 17, 19, 21]`
   - branch 2: `[21, 23, 25, 27]`
   - branch 3: `[31, 33, 35, 37]`

2. Each branch uses filter progression:
   - `[16, 32, 64, 128]`

3. The branch outputs are concatenated and compressed using a `1×1` Conv1D fusion layer to `d_model = 128`.

4. Channel attention is applied after fusion.

5. A sinusoidal positional encoding is added.

6. A Transformer encoder is applied.

7. The classification head is:
   - `Flatten`
   - `Dense(128, relu)`
   - `Dropout(0.2)`
   - `Dense(5, softmax)`

### 7.4 Output files

During training, the notebook creates:

- TensorBoard logs under `logs/<timestamp>/`
- best weights file, e.g. `trans1_smote_tomek_28(7).weights.h5`
- saved model file, e.g. `trans1_smote_tomek_28(7).h5`

### 7.5 Evaluation

The final evaluation cell generates:

- softmax probabilities for the test set;
- predicted labels via `argmax`;
- a `classification_report` for classes `['N', 'S', 'V', 'F', 'Q']`.

For a fuller reproduction package, you may also export:

- confusion matrix;
- per-class precision/recall/F1;
- training and validation loss/accuracy curves;
- parameter count and MAC estimation.

## 8. Notes on manuscript-level reproducibility

This repository is intended to reproduce the **implementation pathway** and the **main MIT-BIH experiment logic** described in the manuscript. If you want the public repository to align more tightly with the paper, it is recommended to include the following additional items:

- a script or notebook for raw-data preprocessing;
- exact train/validation/test split instructions;
- any code used to generate the tables and figures in the manuscript;
- a fixed environment file (`environment.yml`) or fully pinned package versions;
- a short changelog documenting differences between the public notebook and the final manuscript settings.

## 9. Citation / reuse note

If you release this repository publicly, add your preferred citation information here and include an open-source license (for example, MIT License) if you want others to reuse the code.
