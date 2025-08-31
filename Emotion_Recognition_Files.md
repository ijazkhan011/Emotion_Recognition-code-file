# Task 2 — Emotion Recognition from Speech
**Author:** Ijaz Khan  
**Date:** 2025-08-31

---

## Objective
Recognize human emotions (e.g., happy, angry, sad, neutral) from speech audio using deep learning and speech signal processing techniques.

## Overview / Approach
1. **Data**: Use publicly available emotion speech datasets such as **RAVDESS**, **TESS**, or **EMO-DB**. Arrange audio files in folders by emotion label, e.g. `data/angry/*.wav`.
2. **Feature extraction**: Use `librosa` to extract MFCCs (n_mfcc=13 or 40). Two common pipelines:
   - **Aggregated features**: compute mean & std of MFCCs across time → dense network.
   - **Sequence features**: keep MFCC sequence (frames × n_mfcc) → CNN1D / LSTM / CRNN.
3. **Modeling**: Create options for a Dense model (aggregated) and a sequence model (CNN or LSTM).
4. **Evaluation**: Use train/val/test split. Evaluate with Accuracy, Precision, Recall, F1, Confusion Matrix, and per-class ROC-AUC (one-vs-rest).
5. **Deployment**: Save Keras model (`.h5`) and provide an inference script to predict emotion from a WAV file.

---

## Files included in this single submission (copy them into `task2/` folder):
- `extract_features.py` — extract MFCCs from WAV files and save aggregated CSV or sequence `.npz`.
- `train_emotion.py` — train aggregated (Dense) or sequence (CNN/LSTM) model and save to `models/`.
- `infer_emotion.py` — load saved model and predict emotion for a WAV file.
- `requirements_task2.txt` — packages to install.
- `README_task2.md` — short usage guide (included below).

---

## requirements_task2.txt
```
numpy
pandas
librosa
soundfile
scikit-learn
tensorflow
matplotlib
```

---

## extract_features.py
```python
# extract_features.py
# Usage:
# python extract_features.py --input_dir data/ravdess --out_csv data/mfcc_agg.csv --n_mfcc 13 --max_len 80 --save_seq data/mfcc_seq.npz

import argparse
from pathlib import Path
import librosa
import numpy as np
import pandas as pd

def extract_mfcc(path, n_mfcc=13, max_len=80, sr=22050):
    y, _ = librosa.load(path, sr=sr)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    # pad or truncate to max_len frames
    if mfcc.shape[1] < max_len:
        mfcc = np.pad(mfcc, ((0,0),(0,max_len-mfcc.shape[1])), mode='constant')
    else:
        mfcc = mfcc[:, :max_len]
    return mfcc.T  # shape (max_len, n_mfcc)

def aggregate(mfcc_seq):
    # returns mean and std across time -> 2*n_mfcc features
    mean = mfcc_seq.mean(axis=0)
    std = mfcc_seq.std(axis=0)
    return np.hstack([mean, std])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--out_csv", required=False)
    parser.add_argument("--n_mfcc", type=int, default=13)
    parser.add_argument("--max_len", type=int, default=80)
    parser.add_argument("--save_seq", required=False, help="path to save sequences as .npz (X and y)")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    rows = []
    seqs = []
    labels = []
    for label_dir in sorted(input_dir.iterdir()):
        if not label_dir.is_dir(): continue
        label = label_dir.name
        for wav in label_dir.glob("*.wav"):
            try:
                seq = extract_mfcc(wav, n_mfcc=args.n_mfcc, max_len=args.max_len)
                agg = aggregate(seq)
                row = {"file": str(wav), "label": label}
                for i, v in enumerate(agg):
                    row[f"f{i}"] = float(v)
                rows.append(row)
                seqs.append(seq)   # seq shape (max_len, n_mfcc)
                labels.append(label)
            except Exception as e:
                print("skip", wav, e)

    if args.out_csv:
        df = pd.DataFrame(rows)
        df.to_csv(args.out_csv, index=False)
        print("Saved aggregated features to", args.out_csv)
    if args.save_seq:
        X = np.stack(seqs)  # shape (n_samples, max_len, n_mfcc)
        y = np.array(labels)
        np.savez_compressed(args.save_seq, X=X, y=y)
        print("Saved sequence arrays to", args.save_seq)

if __name__ == "__main__":
    main()
```

---

## train_emotion.py
```python
# train_emotion.py
# Usage examples:
# Aggregated features:
# python train_emotion.py --features_csv data/mfcc_agg.csv --type aggregated --out_model models/emotion_agg.h5 --epochs 30
# Sequence features:
# python train_emotion.py --sequence_npz data/mfcc_seq.npz --type sequence --out_model models/emotion_seq.h5 --epochs 50

import argparse
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Conv1D, GlobalAveragePooling1D, LSTM, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping

def build_agg(input_dim, num_classes):
    model = Sequential([
        Dense(256, activation='relu', input_shape=(input_dim,)),
        Dropout(0.4),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def build_seq_cnn(max_len, n_mfcc, num_classes):
    model = Sequential([
        Conv1D(64, 3, activation='relu', input_shape=(max_len, n_mfcc)),
        BatchNormalization(),
        Conv1D(128, 3, activation='relu'),
        GlobalAveragePooling1D(),
        Dropout(0.4),
        Dense(128, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def build_seq_lstm(max_len, n_mfcc, num_classes):
    model = Sequential([
        LSTM(128, input_shape=(max_len, n_mfcc), return_sequences=False),
        Dropout(0.4),
        Dense(64, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_csv", help="aggregated features CSV")
    parser.add_argument("--sequence_npz", help=".npz with X and y")
    parser.add_argument("--type", choices=['aggregated','sequence'], default='aggregated')
    parser.add_argument("--out_model", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--test_size", type=float, default=0.2)
    args = parser.parse_args()

    if args.type == 'aggregated':
        df = pd.read_csv(args.features_csv)
        X = df[[c for c in df.columns if c.startswith('f')]].values
        le = LabelEncoder(); y = le.fit_transform(df['label'].values)
        num_classes = len(le.classes_)
        y_cat = to_categorical(y, num_classes)
        X_train, X_val, y_train, y_val = train_test_split(X, y_cat, test_size=args.test_size, random_state=42, stratify=y)
        model = build_agg(X.shape[1], num_classes)
        es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
        model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=args.epochs, batch_size=32, callbacks=[es])
        model.save(args.out_model)
        print("Saved aggregated model to", args.out_model)

    else:
        data = np.load(args.sequence_npz)
        X = data['X']; y = data['y']
        le = LabelEncoder(); y_enc = le.fit_transform(y)
        num_classes = len(le.classes_)
        y_cat = to_categorical(y_enc, num_classes)
        X_train, X_val, y_train, y_val = train_test_split(X, y_cat, test_size=args.test_size, random_state=42, stratify=y_enc)
        max_len = X.shape[1]; n_mfcc = X.shape[2]
        model = build_seq_cnn(max_len, n_mfcc, num_classes)
        es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
        model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=args.epochs, batch_size=32, callbacks=[es])
        model.save(args.out_model)
        print("Saved sequence model to", args.out_model)

if __name__ == "__main__":
    main()
```

---

## infer_emotion.py
```python
# infer_emotion.py
# Usage:
# python infer_emotion.py --wav somefile.wav --model models/emotion_agg.h5 --model_type aggregated

import argparse
import librosa
import numpy as np
from tensorflow.keras.models import load_model

def extract_agg(wav, n_mfcc=13, max_len=80):
    y, sr = librosa.load(wav, sr=22050)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    if mfcc.shape[1] < max_len:
        mfcc = np.pad(mfcc, ((0,0),(0,max_len-mfcc.shape[1])), mode='constant')
    else:
        mfcc = mfcc[:, :max_len]
    agg = np.hstack([mfcc.mean(axis=1), mfcc.std(axis=1)])
    return agg.reshape(1,-1)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--wav', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--model_type', choices=['aggregated','sequence'], default='aggregated')
    args = parser.parse_args()

    if args.model_type == 'aggregated':
        feat = extract_agg(args.wav)
        model = load_model(args.model)
        p = model.predict(feat)
        idx = p.argmax(axis=1)[0]
        print("Predicted index:", idx, "prob:", float(p.max()))
    else:
        print("Sequence inference not implemented in this simple script. Use the sequence pipeline for that.")
```

---

## README_task2.md (quick usage)
1. Install dependencies:
```
pip install -r requirements_task2.txt
```
2. Prepare dataset directory: `data/<emotion>/*.wav` (e.g., `data/happy/*.wav`)
3. Extract features (both aggregated CSV and sequence NPZ are optional):
```
python extract_features.py --input_dir data --out_csv data/mfcc_agg.csv --save_seq data/mfcc_seq.npz --n_mfcc 13 --max_len 80
```
4. Train aggregated model:
```
python train_emotion.py --features_csv data/mfcc_agg.csv --type aggregated --out_model models/emotion_agg.h5 --epochs 30
```
5. Infer on a new WAV file:
```
python infer_emotion.py --wav example.wav --model models/emotion_agg.h5 --model_type aggregated
```

---

### Notes & next steps
- For better performance: use data augmentation (noise injection, time-stretch, pitch shift), class balancing, and hyperparameter tuning.
- For explainability: use SHAP (for aggregated features) or Grad-CAM / saliency for sequence CNNs.
- If you want, I can now:
  - save these as separate downloadable files (scripts + README + requirements) and provide links, **or**
  - convert them to a single ZIP for download, **or**
  - run a small demo training here (if you want models saved).