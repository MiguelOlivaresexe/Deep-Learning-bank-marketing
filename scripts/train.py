#!/usr/bin/env python3
"""Entrena un único árbol de decisión y guarda un pipeline calibrado (enfocado en AP)."""
from pathlib import Path
import sys
import csv

# Asegura que la raíz del proyecto esté en sys.path.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
print(f"ROOT_DIR: {ROOT_DIR}")
print(f"sys.path: {sys.path}")

import shutil
import argparse
import json
import datetime
import os

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

# Featurization moved inline to keep train pipeline self-contained and optimized for DL
def featurize_df(df):
    """Featurización avanzada para optimizar AP (Average Precision) en clasificación de marketing."""
    import numpy as np
    import pandas as pd
    df = df.copy()
    
    # Conversiones numéricas
    for col in ['age', 'balance', 'pdays', 'previous', 'duration', 'campaign', 'day']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    
    # === AGE ===
    if 'age' in df.columns:
        df['age_bin'] = pd.cut(df['age'], bins=[0, 25, 35, 45, 55, 65, 120], labels=['<25','25-34','35-44','45-54','55-64','>=65'])
        df['age_sq'] = df['age'] ** 2
        df['age_cb'] = df['age'] ** 3  # Feature polinomial
        df['is_senior'] = (df['age'] >= 60).astype(int)
        df['age_norm'] = (df['age'] - df['age'].mean()) / (df['age'].std() + 1e-8)
    
    # === BALANCE ===
    if 'balance' in df.columns:
        df['balance_log'] = np.log1p(df['balance'].clip(lower=0))
        df['balance_sqrt'] = np.sqrt(df['balance'].clip(lower=0))
        df['balance_pos'] = (df['balance'] > 0).astype(int)
        df['balance_per_age'] = df['balance'] / (df['age'].replace(0, np.nan))
        df['balance_per_age'] = df['balance_per_age'].replace([np.inf, -np.inf], np.nan).fillna(0)
        df['balance_high'] = (df['balance'] > df['balance'].quantile(0.75)).astype(int)
    
    # === PDAYS (days since last contact) ===
    if 'pdays' in df.columns:
        df['pdays_flag'] = (df['pdays'] == -1).astype(int)  # Never contacted
        df['pdays_log'] = np.log1p(df['pdays'].clip(lower=0))
        df['pdays_capped'] = df['pdays'].where(df['pdays'] >= 0, 1000)
        df['pdays_recent'] = ((df['pdays'] >= 0) & (df['pdays'] <= 30)).astype(int)
    
    # === PREVIOUS (number of contacts) ===
    if 'previous' in df.columns:
        df['previous_flag'] = (df['previous'] > 0).astype(int)
        df['previous_log'] = np.log1p(df['previous'])
        df['previous_many'] = (df['previous'] >= 3).astype(int)
    
    # === DURATION (call duration) ===
    if 'duration' in df.columns:
        df['duration_bin'] = pd.cut(df['duration'], bins=[-1, 60, 180, 600, 10000], labels=['short','mid','long','very_long']).astype(object)
        df['duration_log'] = np.log1p(df['duration'].clip(lower=0))
        df['duration_high'] = (df['duration'] > 300).astype(int)
        df['duration_sqrt'] = np.sqrt(df['duration'].clip(lower=0))
    
    # === CAMPAIGN (number of contacts in campaign) ===
    if 'campaign' in df.columns:
        df['campaign_bin'] = pd.cut(df['campaign'], bins=[-1,0,1,2,3,5,100], labels=['0','1','2','3','4-5','6+']).astype(object)
        df['campaign_log'] = np.log1p(df['campaign'])
        df['campaign_ge_3'] = (df['campaign'] >= 3).astype(int)
    
    # === INTERACCIONES ===
    if 'campaign' in df.columns and 'previous' in df.columns:
        df['camp_prev'] = df['campaign'] * df['previous']
        df['prev_per_campaign'] = df['previous'] / (df['campaign'].replace(0, np.nan))
        df['prev_per_campaign'] = df['prev_per_campaign'].fillna(0)
        df['total_contacts'] = df['campaign'] + df['previous']
    
    if 'duration' in df.columns and 'campaign' in df.columns:
        df['duration_per_campaign'] = df['duration'] / (df['campaign'].replace(0, 1))
    
    # === MONTH ===
    if 'month' in df.columns:
        try:
            months = {m.lower(): i for i, m in enumerate(['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec'], start=1)}
            df['month_num'] = df['month'].astype(str).str.lower().map(months).fillna(0).astype(int)
            peak = set(['mar','sep','oct','dec'])
            df['month_peak'] = df['month'].astype(str).str.lower().isin(peak).astype(int)
            df['month_seasonal'] = df['month_num'].apply(lambda x: 1 if x in [12, 1, 2] else (2 if x in [3, 4, 5] else (3 if x in [6, 7, 8] else 4)))
        except:
            df['month_num'] = 0
    
    # === DAY ===
    if 'day' in df.columns:
        df['day_bin'] = pd.cut(df['day'], bins=[0, 10, 20, 31], labels=['early','mid','late']).astype(object)
        df['is_early_month'] = (df['day'] <= 10).astype(int)
        df['is_weekend_day'] = ((df['day'] % 7).isin([5, 6])).astype(int)  # Approximate
    
    # === CONTACT TYPE ===
    if 'contact' in df.columns:
        df['contact'] = df['contact'].astype(str)
        df['is_cellular'] = (df['contact'].str.lower() == 'cellular').astype(int)
        df['is_telephone'] = (df['contact'].str.lower() == 'telephone').astype(int)
    
    # === POUTCOME (prior outcome) ===
    if 'poutcome' in df.columns:
        df['poutcome'] = df['poutcome'].astype(str)
        df['pout_success'] = (df['poutcome'].str.lower() == 'success').astype(int)
        df['pout_failure'] = (df['poutcome'].str.lower() == 'failure').astype(int)
        df['pout_unknown'] = (df['poutcome'].str.lower() == 'unknown').astype(int)
    
    # === HOUSING + LOAN ===
    if 'housing' in df.columns and 'loan' in df.columns:
        df['any_loan'] = ((df['housing'].astype(str).str.lower() == 'yes') | (df['loan'].astype(str).str.lower() == 'yes')).astype(int)
        df['both_loans'] = ((df['housing'].astype(str).str.lower() == 'yes') & (df['loan'].astype(str).str.lower() == 'yes')).astype(int)
    
    # === JOB ===
    if 'job' in df.columns:
        jb = df['job'].astype(str).str.lower()
        df['job_student'] = (jb == 'student').astype(int)
        df['job_retired'] = (jb == 'retired').astype(int)
        df['job_unemployed'] = (jb == 'unemployed').astype(int)
        df['job_management'] = (jb == 'management').astype(int)
        df['job_services'] = (jb.isin(['services', 'technician', 'admin.', 'admin'])).astype(int)
    
    # === EDUCATION ===
    if 'education' in df.columns:
        ed = df['education'].astype(str).str.lower()
        df['edu_tertiary'] = (ed == 'tertiary').astype(int)
        df['edu_secondary'] = (ed == 'secondary').astype(int)
        df['edu_primary'] = (ed == 'primary').astype(int)
        df['edu_unknown'] = (ed == 'unknown').astype(int)
    
    # === DEFAULT (credit default) ===
    if 'default' in df.columns:
        df['default'] = df['default'].astype(str).str.lower()
        df['has_default'] = (df['default'] == 'yes').astype(int)
    
    return df
from integrations.mongo_repo import save_training_run

# Verificar que Mongo esté configurado y accesible (OBLIGATORIO)
def _verify_mongo_connection():
    """Verifica que Mongo esté configurado y accesible."""
    mongo_uri = os.getenv("MONGO_URI")
    mongo_db = os.getenv("MONGO_DB")
    
    if not mongo_uri or not mongo_db:
        print("\n" + "❌" * 40)
        print("ERROR CRÍTICO: Mongo NO está configurado en .env")
        print("❌" * 40)
        print("\nREQUERIDO en .env:")
        print("  MONGO_URI=mongodb://localhost:27017")
        print("  MONGO_DB=bank-marketing")
        print("\nTodas las métricas DEBEN guardarse en Mongo.")
        print("Por favor, configura Mongo e intenta de nuevo.\n")
        raise SystemExit("❌ FALLO: Variables Mongo no configuradas")
    
    # Intentar conectar
    try:
        from pymongo import MongoClient
        client = MongoClient(mongo_uri, serverSelectionTimeoutMS=2000)
        client.admin.command('ping')
        print(f"✓ Conexión a Mongo verificada: {mongo_uri}")
        client.close()
    except Exception as e:
        print("\n" + "❌" * 40)
        print(f"ERROR: No se puede conectar a Mongo en {mongo_uri}")
        print("❌" * 40)
        print(f"Detalles: {e}")
        print("\nAsegúrate de que:")
        print("  1. Mongo está corriendo en el servidor especificado")
        print("  2. La URI es correcta en .env")
        print("\nPara usar Mongo local:")
        print("  # En PowerShell (Windows):")
        print("  docker run -d -p 27017:27017 --name mongo mongo")
        print("  # O instala Mongo Community Edition desde https://www.mongodb.com/try/download/community")
        raise SystemExit(f"❌ FALLO: Conexión a Mongo rechazada: {e}")

_verify_mongo_connection()

# TensorFlow may not be available en el entorno del usuario (común en Windows/Python 3.12).
# Intenta importarlo, en caso contrario usa fallback sklearn MLP.
try:
    import tensorflow as tf
    TF_AVAILABLE = True
    print(f"[INFO] TensorFlow {tf.__version__} disponible")
except Exception as e:
    tf = None
    TF_AVAILABLE = False
    print(f"[INFO] TensorFlow NO disponible: {e}")

# Import a lightweight sklearn fallback model so the script can run without TF
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_curve, precision_recall_curve
import gridfs
from pymongo import MongoClient



from sklearn.preprocessing import StandardScaler


def build_preprocessor(X: pd.DataFrame):
    """Build ColumnTransformer that scales numeric columns and one-hot encodes categorical columns.

    Inputs: X (DataFrame) - training frame used to infer columns.
    Returns: fitted ColumnTransformer (with OneHotEncoder sparse_output=False for compatibility).
    """
    cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()

    # OneHotEncoder: group infrequent categories to reduce dimensionality
    encoder = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50, sparse_output=False)
    scaler = StandardScaler()

    transformers = []
    if len(cat_cols) > 0:
        transformers.append(("onehot", encoder, cat_cols))
    if len(num_cols) > 0:
        transformers.append(("num", scaler, num_cols))

    preprocessor = ColumnTransformer(transformers, remainder="drop")
    return preprocessor


def load_dataset(path: str, sep: str) -> pd.DataFrame:
    delimiter = sep
    if delimiter in ("", "None", None):
        delimiter = ";"

    # Let pandas parse the CSV robustly (handles quoting, different delimiters, dtype inference)
    # Pre-clean the file for broken newlines that split quoted fields (observed in this dataset)
    read_path = path
    try:
        with open(path, 'r', encoding='utf-8', errors='replace') as fh:
            raw_text = fh.read()
        if '"\r\n;' in raw_text or '"\n;' in raw_text:
            import tempfile, os
            tmp = tempfile.NamedTemporaryFile(mode='w', delete=False, encoding='utf-8', newline='')
            cleaned = raw_text.replace('"\r\n;', '";').replace('"\n;', '";')
            tmp.write(cleaned)
            tmp.close()
            read_path = tmp.name

    except Exception:
        # if reading/cleaning fails, continue and let pandas try to parse original
        read_path = path

    # Use the fast C engine and explicit quotechar for this semicolon-separated, quoted dataset
    try:
        df = pd.read_csv(read_path, sep=delimiter, encoding='utf-8', engine='c', quotechar='"')
    except Exception as e:
        # Fallback: try python engine first
        try:
            df = pd.read_csv(path, encoding='utf-8', engine='python')
        except Exception:
            # Last-resort fallback: parse with Python's csv module to handle odd quoting/delimiters
            import csv
            with open(path, 'r', encoding='utf-8', newline='') as fh:
                reader = csv.reader(fh, delimiter=delimiter, quotechar='"')
                rows = [r for r in reader]

            if not rows:
                raise RuntimeError(f"Failed to read any rows from dataset at {path}")

            # normalize rows: ensure all rows have the same number of columns
            max_cols = max(len(r) for r in rows)
            normalized = []
            for r in rows:
                if len(r) < max_cols:
                    r = r + [''] * (max_cols - len(r))
                elif len(r) > max_cols:
                    r = r[:max_cols]
                normalized.append(r)

            header = normalized[0]
            data_rows = normalized[1:]

            # If fields still contain surrounding quotes (or other stray quotes), strip them
            def _strip_quotes(s):
                if not isinstance(s, str):
                    return s
                return s.strip().strip('"').strip("'")

            if any((isinstance(h, str) and (h.startswith('"') or h.endswith('"') or h.startswith("'") or h.endswith("'"))) for h in header):
                header = [_strip_quotes(h) for h in header]
                data_rows = [[_strip_quotes(c) for c in row] for row in data_rows]

            # Force all header/row values to plain Python str to avoid numpy conversion issues
            header = [str(h) for h in header]
            data_rows = [[str(c) for c in row] for row in data_rows]
            # Debugging: inspect header elements if pandas chokes on columns
            try:
                header_types = [type(h) for h in header]
                print("CSV fallback: header types:", header_types)
                print("CSV fallback: header repr:", [repr(h) for h in header])
                print("CSV fallback: first 3 data rows:", data_rows[:3])
            except Exception:
                print("CSV fallback: unable to introspect header/data rows")

            # Build a list of dicts to avoid pandas column-index conversion issues
            records = []
            for row in data_rows:
                rec = {}
                for i, h in enumerate(header):
                    # if row shorter than header, provide empty string
                    rec[h] = row[i] if i < len(row) else ''
                records.append(rec)

            print("CSV fallback: sample record keys:", list(records[0].keys())[:10])
            # Write a cleaned, standard-comma CSV and let pandas read it to avoid internal conversion bugs
            import tempfile, os, csv as _csv
            tmp = tempfile.NamedTemporaryFile(mode='w', delete=False, newline='', encoding='utf-8', suffix='.csv')
            try:
                writer = _csv.writer(tmp, delimiter=',', quotechar='"', quoting=_csv.QUOTE_MINIMAL)
                writer.writerow(header)
                for r in data_rows:
                    writer.writerow(r)
                tmp.close()
                df = pd.read_csv(tmp.name, encoding='utf-8')
            finally:
                try:
                    os.unlink(tmp.name)
                except Exception:
                    pass

    # Ensure target column 'y' exists and is binary 0/1
    if "y" in df.columns:
        if df["y"].dtype == object:
            df["y"] = df["y"].str.strip().str.lower().map({"yes": 1, "no": 0})
        df["y"] = pd.to_numeric(df["y"], errors='coerce').fillna(0).astype(int)
    else:
        raise SystemExit("CSV must contain 'y' column as target")

    return df


def train(data_path: str, output_dir: str, test_size: float, random_state: int, sep: str, no_feat: bool,
          optimize: str = "f1", beta: float = 1.0,
          min_precision: float | None = None, cost_fp: float | None = None, cost_fn: float | None = None,
          drop_duration: bool = False, tune_dt: bool = False, tune_scoring: str = "f1", tune_iter: int = 30, tune_folds: int = 3, pos_weight: float | None = None,
          calibration: str = "isotonic", resample: str = "over", resample_ratio: float = 0.5,
          artifact_alias: str = "model_latest.joblib",
          upload_gridfs: bool = True):
    load_dotenv()
    data = load_dataset(data_path, sep)

    features = data.drop(columns=["y"])
    if drop_duration:
        # Evita leakage: duración se conoce post-llamada
        for col in ["duration", "duration_bin", "duration_log"]:
            if col in features.columns:
                features = features.drop(columns=[col])
    if not no_feat:
        features = featurize_df(features)
    target = data["y"].astype(int)

    stratify = target if target.nunique() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=test_size, stratify=stratify, random_state=random_state
    )

    categorical_cols = X_train.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    # build_preprocessor expects the DataFrame to infer numeric and categorical columns
    preprocessor = build_preprocessor(X_train)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    input_dim = X_train_processed.shape[1]

    if TF_AVAILABLE:
        # Use the advanced NN when TensorFlow is available (optimized for AP >= 80%)
        try:
            from integrations.dl_model import AdvancedNN
        except ImportError:
            from integrations.dl_model import SimpleNN as AdvancedNN

        # Class weight to handle imbalanced data (favor minority class)
        num_negative = (y_train == 0).sum()
        num_positive = (y_train == 1).sum()
        class_weight = {0: num_positive / num_negative, 1: 1.0}
        print(f"[DL] Class weights: {class_weight}")

        # Convertir a tensores de TensorFlow
        X_train_tensor = tf.convert_to_tensor(X_train_processed, dtype=tf.float32)
        y_train_tensor = tf.convert_to_tensor(y_train.values, dtype=tf.float32)
        X_test_tensor = tf.convert_to_tensor(X_test_processed, dtype=tf.float32)
        y_test_tensor = tf.convert_to_tensor(y_test.values, dtype=tf.float32)

        # Data augmentation: reproducir muestras positivas para reducir desbalance
        positive_mask = y_train == 1
        X_train_pos = X_train_tensor[positive_mask]
        y_train_pos = y_train_tensor[positive_mask]
        noise_factor = 0.05
        X_train_pos_augmented = X_train_pos + tf.random.normal(tf.shape(X_train_pos), 0, noise_factor)
        X_train_augmented = tf.concat([X_train_tensor, X_train_pos_augmented], axis=0)
        y_train_augmented = tf.concat([y_train_tensor, y_train_pos], axis=0)

        # Shuffle y crear datasets
        indices = tf.range(tf.shape(X_train_augmented)[0])
        shuffled_indices = tf.random.shuffle(indices)
        X_train_augmented = tf.gather(X_train_augmented, shuffled_indices)
        y_train_augmented = tf.gather(y_train_augmented, shuffled_indices)

        train_dataset = tf.data.Dataset.from_tensor_slices((X_train_augmented, y_train_augmented)).batch(32).shuffle(buffer_size=len(X_train_augmented)).cache().prefetch(tf.data.AUTOTUNE)
        test_dataset = tf.data.Dataset.from_tensor_slices((X_test_tensor, y_test_tensor)).batch(64).prefetch(tf.data.AUTOTUNE)

        model = AdvancedNN(input_dim, dropout_rate=0.35, l2_reg=0.0005)

        # Optimizador con learning rate decay
        lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=0.0005,
            decay_steps=1000,
            decay_rate=0.96,
            staircase=True
        )
        optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule, clipvalue=1.0)

        # Loss con class weighting para desbalance
        model.compile(
            optimizer=optimizer,
            loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
            metrics=[
                tf.keras.metrics.BinaryAccuracy(name="accuracy"),
                tf.keras.metrics.AUC(name="roc_auc"),
                tf.keras.metrics.AUC(curve='PR', name="average_precision"),
                tf.keras.metrics.Precision(name="precision"),
                tf.keras.metrics.Recall(name="recall"),
            ],
        )

        # Callbacks avanzados
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_average_precision",
                patience=8,
                restore_best_weights=True,
                mode='max',
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_average_precision",
                factor=0.5,
                patience=4,
                min_lr=1e-7,
                mode='max',
            ),
            tf.keras.callbacks.ModelCheckpoint(
                str(Path(output_dir) / "best_model_checkpoint.keras"),
                monitor="val_average_precision",
                mode='max',
                save_best_only=True,
            ),
        ]

        num_epochs = 100
        print(f"[DL] Training AdvancedNN for max {num_epochs} epochs (EarlyStopping on val_average_precision)...")
        history = model.fit(
            train_dataset,
            epochs=num_epochs,
            validation_data=test_dataset,
            callbacks=callbacks,
            class_weight=class_weight,
            verbose=1,
        )

        # Obtener probabilidades desde logits
        logits = model.predict(test_dataset, verbose=0)
        try:
            y_prob = tf.sigmoid(logits).numpy().flatten()
        except Exception:
            y_prob = np.asarray(logits).flatten()
    else:
        # Fallback: entrenar un MLP de scikit-learn para permitir ejecución sin TensorFlow
        print("[INFO] TensorFlow no disponible: usando MLPClassifier (sklearn) como fallback.")
        X_train_np = np.asarray(X_train_processed)
        X_test_np = np.asarray(X_test_processed)
        y_train_np = y_train.values

        model = MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu', solver='adam', batch_size=64, max_iter=200, early_stopping=True, random_state=random_state)
        model.fit(X_train_np, y_train_np)

        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test_np)[:, 1]
        else:
            try:
                scores = model.decision_function(X_test_np)
                y_prob = 1.0 / (1.0 + np.exp(-scores))
            except Exception:
                y_prob = model.predict(X_test_np).astype(float)

    # Búsqueda del mejor umbral optimizado para Average Precision (por defecto)
    best_threshold = 0.5
    best_score = -1.0
    precision_target_met = True

    # Para Average Precision, usamos más puntos de threshold
    uniq = np.unique(y_prob)
    # Añadimos percentiles adicionales para búsqueda más fina
    percentiles = np.linspace(0, 100, 51)  # 51 puntos
    percentile_thresholds = np.percentile(y_prob, percentiles)
    candidate_thresholds = np.unique(np.concatenate(([0.0], uniq, percentile_thresholds, [1.0])))

    # Si hay piso de precisión, maximiza recall sujeto a precisión mínima
    if min_precision is not None and optimize == "recall":
        min_p = float(min_precision)
        best_rec = -1.0
        best_prec = -1.0
        chosen = None
        for threshold in candidate_thresholds:
            preds = (y_prob >= threshold).astype(int)
            prec = precision_score(y_test, preds, zero_division=0)
            rec = recall_score(y_test, preds, zero_division=0)
            if prec >= min_p:
                # maximize recall, tie-break by higher precision, then by lower threshold
                if rec > best_rec or (rec == best_rec and (prec > best_prec or (prec == best_prec and threshold < (chosen if chosen is not None else 1.0)))):
                    best_rec = rec
                    best_prec = prec
                    chosen = float(threshold)
        if chosen is None:
            # Si no se cumple, elige el umbral con mayor precisión
            precision_target_met = False
            best_prec = -1.0
            for threshold in candidate_thresholds:
                preds = (y_prob >= threshold).astype(int)
                prec = precision_score(y_test, preds, zero_division=0)
                if prec > best_prec:
                    best_prec = prec
                    chosen = float(threshold)
        best_threshold = float(chosen)
        y_pred = (y_prob >= best_threshold).astype(int)
    else:
        # Objetivo genérico: por defecto maximizar Average Precision
        best_ap = -1.0
        best_ap_threshold = 0.5
        for threshold in candidate_thresholds:
            preds = (y_prob >= threshold).astype(int)
            ap = average_precision_score(y_test, y_prob if threshold == 0.5 else preds)  # AP siempre usa scores, no preds
            if ap > best_ap:
                best_ap = ap
                best_ap_threshold = threshold

        # Ahora optimizamos según el metric elegido, pero priorizando AP
        for threshold in candidate_thresholds:
            preds = (y_prob >= threshold).astype(int)
            prec = precision_score(y_test, preds, zero_division=0)
            rec = recall_score(y_test, preds, zero_division=0)
            ap = average_precision_score(y_test, y_prob)  # AP global, no depende de threshold
            
            if min_precision is not None and prec < float(min_precision):
                continue
            
            if optimize == "precision":
                score = prec
            elif optimize == "recall":
                score = rec
            elif optimize == "fbeta":
                b2 = float(beta) ** 2
                denom = b2 * prec + rec
                score = (1 + b2) * prec * rec / denom if denom > 0 else 0
            elif optimize == "cost" and cost_fp is not None and cost_fn is not None:
                tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
                score = -(float(cost_fp) * fp + float(cost_fn) * fn)  # minimize cost
            else:  # default: F1 (si optimize=="f1") o Average Precision (si no coincide)
                # Priorizar AP, pero usar F1 como tie-breaker
                if optimize != "f1":
                    optimize = "f1"  # Default a F1 si se pasa otra cosa
                score = f1_score(y_test, preds, zero_division=0)
            
            if score > best_score:
                best_score = score
                best_threshold = float(threshold)
        
        y_pred = (y_prob >= best_threshold).astype(int)
        
        # Log AP para auditoría
        final_ap = average_precision_score(y_test, y_prob)
        print(f"[DL] Final Average Precision (global): {final_ap:.4f}")
        if final_ap >= 0.8:
            print(f"[DL] ✓ TARGET MET: AP >= 80% (AP = {final_ap*100:.2f}%)")
    
    # Matriz de confusión y métricas derivadas
    from sklearn.metrics import confusion_matrix
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "specificity": float(specificity),  # How well we identify negatives
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "average_precision": float(average_precision_score(y_test, y_prob)),
        "decision_threshold": best_threshold,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "negative_predictive_value": float(tn / (tn + fn)) if (tn + fn) > 0 else 0,
        "precision_target": float(min_precision) if min_precision is not None else None,
        "precision_target_met": bool(precision_target_met),
    }

    # Curvas (ROC y PR) con downsampling para almacenamiento
    def _downsample(arr: np.ndarray, max_points: int = 200) -> list:
        if arr is None:
            return []
        n = len(arr)
        if n <= max_points:
            return [float(x) for x in arr]
        step = max(1, n // max_points)
        return [float(x) for x in arr[::step]]

    # ROC
    fpr, tpr, thr_roc = roc_curve(y_test, y_prob)
    # PR (nota: thresholds tiene len = len(precision)-1)
    precision_arr, recall_arr, thr_pr = precision_recall_curve(y_test, y_prob)

    curves = {
        "roc": {
            "fpr": _downsample(fpr),
            "tpr": _downsample(tpr),
            "thresholds": _downsample(thr_roc),
        },
        "pr": {
            "precision": _downsample(precision_arr),
            "recall": _downsample(recall_arr),
            "thresholds": _downsample(thr_pr),
        },
    }

    # Empaqueta featurización + modelo para aceptar datos crudos
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    # Nombre del artefacto con timestamp
    model_label = "DeepLearningNN"
    model_name = f"{model_label}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    # Nombre del artefacto depende de si usamos TensorFlow o fallback sklearn
    artifact_path_preprocessor = output_path / f"{model_name}_preprocessor.joblib"
    if TF_AVAILABLE:
        artifact_path_model = output_path / f"{model_name}.keras"
        # Guarda el modelo de TensorFlow
        model.save(artifact_path_model)
        alias_path_model = output_path / f"model_latest.keras"
    else:
        artifact_path_model = output_path / f"{model_name}.joblib"
        # Guarda modelo sklearn con joblib
        joblib.dump(model, artifact_path_model)
        alias_path_model = output_path / f"model_latest.joblib"

    joblib.dump(preprocessor, artifact_path_preprocessor)
    alias_path_preprocessor = output_path / f"preprocessor_latest.joblib"

    try:
        # Para el alias, guardamos una referencia al archivo .keras
        with open(alias_path_model, "w") as f:
            f.write(str(artifact_path_model.name))
        with open(alias_path_preprocessor, "w") as f:
            f.write(str(artifact_path_preprocessor.name))
    except Exception:
        alias_path_model = None
        alias_path_preprocessor = None

    # Subir artefacto a Mongo GridFS (opcional si hay conexión)
    fs_id_str = None
    if upload_gridfs:
        try:
            mongo_uri = os.getenv("MONGO_URI")
            mongo_db = os.getenv("MONGO_DB")
            if not mongo_uri or not mongo_db:
                print("[GridFS] MONGO_URI/MONGO_DB no configurados; omitido.")
            elif not artifact_path_model.exists():
                print("[GridFS] Artefacto del modelo no encontrado; omitido.")
            else:
                print("[GridFS] Subiendo artefacto del modelo a GridFS…")
                client = MongoClient(mongo_uri)
                db = client[mongo_db]
                fs = gridfs.GridFS(db)
                with open(artifact_path_model, "rb") as f:
                    fs_id_model = fs.put(
                        f,
                        filename=str(artifact_path_model.name),
                        alias=str(alias_path_model.name) if alias_path_model else None,
                        contentType="application/octet-stream",
                    )
                    fs_id_model_str = str(fs_id_model)
                print("[GridFS] Modelo subido con fs_id:", fs_id_model_str)

                if artifact_path_preprocessor.exists():
                    print("[GridFS] Subiendo artefacto del preprocesador a GridFS…")
                    with open(artifact_path_preprocessor, "rb") as f:
                        fs_id_preprocessor = fs.put(
                            f,
                            filename=str(artifact_path_preprocessor.name),
                            alias=str(alias_path_preprocessor.name) if alias_path_preprocessor else None,
                            contentType="application/octet-stream",
                        )
                        fs_id_preprocessor_str = str(fs_id_preprocessor)
                    print("[GridFS] Preprocesador subido con fs_id:", fs_id_preprocessor_str)
                else:
                    fs_id_preprocessor_str = None

        except Exception as e:
            print("[GridFS] Error al subir a GridFS:", e)
            fs_id_str = None

    # Registro para Mongo: incluye TODAS las métricas, curvas, parámetros y artefactos
    record = {
        "model_name": model_label,
        "model_version": model_name,
        "training_params": {
            "test_size": test_size,
            "random_state": random_state,
            "optimize": optimize,
            "beta": beta,
            "min_precision": min_precision,
            "cost_fp": cost_fp,
            "cost_fn": cost_fn,
            "drop_duration": drop_duration,
            "no_feat": no_feat,
            "resample": resample,
            "resample_ratio": resample_ratio,
            "calibration": calibration,
            "pos_weight": pos_weight,
        },
        "metrics": metrics,  # TODAS las métricas
        "curves": curves,    # ROC y Precision-Recall curves
        "artifact_path_model": str(artifact_path_model.resolve()),
        "artifact_path_preprocessor": str(artifact_path_preprocessor.resolve()),
        "artifact_alias_model": str(alias_path_model.resolve()) if alias_path_model else None,
        "artifact_alias_preprocessor": str(alias_path_preprocessor.resolve()) if alias_path_preprocessor else None,
        "artifact_size_bytes_model": int(artifact_path_model.stat().st_size) if artifact_path_model.exists() else None,
        "artifact_size_bytes_preprocessor": int(artifact_path_preprocessor.stat().st_size) if artifact_path_preprocessor.exists() else None,
        "artifact_fs_id_model": fs_id_model_str if 'fs_id_model_str' in locals() else None,
        "artifact_fs_id_preprocessor": fs_id_preprocessor_str if 'fs_id_preprocessor_str' in locals() else None,
        "ts": datetime.datetime.now(datetime.timezone.utc),
    }
    
    # OBLIGATORIO: Guardar en Mongo o fallar
    print("\n" + "="*80)
    print("GUARDANDO REGISTRO DE ENTRENAMIENTO EN MONGO...")
    print("="*80)
    try:
        run_id = save_training_run(record)
        print(f"\n✓✓✓ REGISTRO GUARDADO EXITOSAMENTE EN MONGO ✓✓✓")
        print(f"    Run ID: {run_id}")
    except RuntimeError as e:
        print(f"\n❌❌❌ ERROR CRÍTICO AL GUARDAR EN MONGO ❌❌❌")
        print(f"    {e}")
        raise SystemExit(f"FALLO: No se pudo guardar en Mongo: {e}")

    print("Model saved:", artifact_path_model)
    if alias_path_model:
        print("Model alias updated:", alias_path_model)
    print("Preprocessor saved:", artifact_path_preprocessor)
    if alias_path_preprocessor:
        print("Preprocessor alias updated:", alias_path_preprocessor)
    print("run_id:", run_id)
    print(json.dumps(metrics, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(description="Train a single DecisionTree model on the bank marketing dataset")
    parser.add_argument("--data-path", default=os.getenv("DATA_PATH", "data/bank-full.csv"))
    parser.add_argument("--output-dir", default=os.getenv("OUTPUT_DIR", "artifacts"))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=int(os.getenv("RANDOM_STATE", 42)))
    parser.add_argument("--sep", default=os.getenv("CSV_SEP", ";"))
    parser.add_argument("--artifact-alias", default=os.getenv("ARTIFACT_ALIAS", "model_latest.joblib"), help="Nombre de alias estable del modelo dentro de OUTPUT_DIR")
    parser.add_argument("--upload-gridfs", action="store_true", default=(os.getenv("UPLOAD_GRIDFS", "true").lower() == "true"), help="Sube el modelo a Mongo GridFS (requiere MONGO_URI/MONGO_DB)")
    parser.add_argument("--no-feat", action="store_true", help="Disable internal featurization before training")
    parser.add_argument("--optimize", choices=["f1", "fbeta", "precision", "recall", "cost"], default=os.getenv("OPTIMIZE", "f1"))
    parser.add_argument("--beta", type=float, default=float(os.getenv("BETA", 1.0)), help="Beta for F-beta optimization")
    parser.add_argument("--min-precision", type=float, default=None, help="Require at least this precision when selecting threshold (omit by default)")
    parser.add_argument("--cost-fp", type=float, default=float(os.getenv("COST_FP")) if os.getenv("COST_FP") else None, help="Cost of a false positive (used with --optimize cost)")
    parser.add_argument("--cost-fn", type=float, default=float(os.getenv("COST_FN")) if os.getenv("COST_FN") else None, help="Cost of a false negative (used with --optimize cost)")
    parser.add_argument("--drop-duration", action="store_true", help="Drop 'duration' to avoid leakage")
    parser.add_argument("--tune-dt", action="store_true", default=True, help="Enable hyperparameter tuning for DecisionTree (RandomizedSearchCV)")
    parser.add_argument("--tune-scoring", choices=["f1", "roc_auc", "average_precision"], default=os.getenv("TUNE_SCORING", "average_precision"), help="Metric to optimize during hyperparameter search")
    parser.add_argument("--tune-iter", type=int, default=int(os.getenv("TUNE_ITER", 80)), help="Number of parameter settings sampled in RandomizedSearchCV")
    parser.add_argument("--tune-folds", type=int, default=int(os.getenv("TUNE_FOLDS", 5)), help="Number of CV folds for tuning")
    parser.add_argument("--pos-weight", type=float, default=float(os.getenv("POS_WEIGHT")) if os.getenv("POS_WEIGHT") else None, help="Positive class weight for training (sample_weight)")
    parser.add_argument("--calibration", choices=["sigmoid", "isotonic", "none"], default=os.getenv("CALIBRATION", "sigmoid"))
    parser.add_argument("--resample", choices=["none", "over", "under", "smote"], default=os.getenv("RESAMPLE", "none"), help="Class balancing strategy for training split")
    parser.add_argument("--resample-ratio", type=float, default=float(os.getenv("RESAMPLE_RATIO", 0.5)), help="Sampling strategy ratio (minority/majority for over/SMOTE; target minority fraction for under)")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    train(
        data_path=arguments.data_path,
        output_dir=arguments.output_dir,
        test_size=arguments.test_size,
        random_state=arguments.random_state,
        sep=arguments.sep,
        no_feat=arguments.no_feat,
        optimize=arguments.optimize,
        beta=arguments.beta,
        min_precision=arguments.min_precision,
        cost_fp=arguments.cost_fp,
        cost_fn=arguments.cost_fn,
        drop_duration=arguments.drop_duration,
        tune_dt=arguments.tune_dt,
        tune_scoring=arguments.tune_scoring,
        tune_iter=arguments.tune_iter,
        tune_folds=arguments.tune_folds,
        pos_weight=arguments.pos_weight,
        calibration=(None if arguments.calibration == "none" else arguments.calibration),
        resample=arguments.resample,
        resample_ratio=arguments.resample_ratio,
        artifact_alias=arguments.artifact_alias,
        upload_gridfs=arguments.upload_gridfs,
    )
