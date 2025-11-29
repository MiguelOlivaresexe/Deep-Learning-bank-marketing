# Bank Marketing — Entrenador

Este repositorio contiene un flujo de trabajo para el entrenamiento de modelos sobre el conjunto de datos de marketing bancario (`data/bank-full.csv`). El flujo de trabajo incluye: ingeniería de características, entrenamiento, optimización del umbral de decisión y persistencia de artefactos y métricas en una base de datos MongoDB.

Resumen de mejoras relevantes:

- Verificación explícita y obligatoria de la conectividad con MongoDB al inicio del proceso; si la base de datos no está accesible, la ejecución finaliza con error para garantizar la persistencia de métricas.
- Persistencia de artefactos (modelo y preprocesador) mediante GridFS y registro completo de métricas en la colección configurada en `.env` (por defecto `training_runs`).
- Mecanismo de rescate (fallback) que emplea `scikit-learn` (MLPClassifier) cuando la importación de TensorFlow falla; esto permite que el pipeline complete y que las métricas y artefactos se registren incluso en entornos donde TensorFlow no esté disponible.
- Registro (logging) detallado de las operaciones de conexión e inserción en MongoDB para facilitar la depuración.

--- 

## 🧱 Estructura del proyecto

```
bank-marketing-ml-mvc/
├── artifacts/                 # Modelos y preprocesadores guardados
├── data/
│   └── bank-full.csv          # Dataset (separador: `;`)
├── integrations/
│   ├── dl_model.py            # Arquitecturas NN (AdvancedNN y fallback)
│   ├── mongo_repo.py          # Lógica para guardar runs en MongoDB (y GridFS)
│   └── featurize.py (opcional)# Ingeniería de variables (a veces inline en scripts/train.py)
├── scripts/
│   └── train.py               # Entrenamiento principal (CLI)
├── requirements.txt
└── README.md
```

Entrenador de una red neuronal de Deep Learning para el dataset clásico de marketing bancario. Guarda el modelo, registra métricas en MongoDB y prioriza reproducibilidad.

---

## 🚀 ¿Qué incluye?

- Entrenamiento de una red neuronal simple con TensorFlow/Keras.
- Registro de métricas en **MongoDB** y guardado del artefacto en `artifacts/`.

---

 # 📊 Bank Marketing — Entrenador (actualizado)

Este repositorio contiene un pipeline para entrenar modelos sobre el dataset de marketing bancario (`data/bank-full.csv`), con ingeniería de características, entrenamiento, umbralización optimizada y persistencia de artefactos y métricas en **MongoDB**.

Esta versión incluye mejoras y garantías importantes:

- Verificación obligatoria de la conexión a Mongo al inicio. Si Mongo no está accesible, el proceso falla (las métricas deben guardarse en la DB según `.env`).
- Guardado de artefactos por GridFS (modelo y preprocesador) y registro completo de métricas en la colección configurada en `.env` (por defecto `training_runs`).
- Fallback a `scikit-learn` (MLPClassifier) cuando TensorFlow no está disponible o falla al importarse (problema común en Windows con Python 3.12).
- Logging detallado para depurar zumos de guardado en Mongo.

---

## 🧱 Estructura del proyecto

```
bank-marketing-ml-mvc/
├── artifacts/                 # Modelos y preprocesadores guardados
├── data/
│   └── bank-full.csv          # Dataset (separador: `;`)
├── integrations/
│   ├── dl_model.py            # Arquitecturas NN (AdvancedNN y fallback)
│   ├── mongo_repo.py          # Lógica para guardar runs en MongoDB (y GridFS)
│   └── featurize.py (opcional)# Ingeniería de variables (a veces inline en scripts/train.py)
├── scripts/
│   └── train.py               # Entrenamiento principal (CLI)
├── requirements.txt
└── README.md
```

---

## ✅ Requisitos y entorno

- Python 3.12 (esta repo fue desarrollada en 3.12.2). Se recomienda usar el `venv` provisto en las instrucciones.
- Recomendado (en `requirements.txt`): pandas, numpy, scikit-learn, imbalanced-learn, joblib, pymongo, python-dotenv, gridfs. TensorFlow aparece en requisitos pero puede fallar en Windows/3.12.

Instalación rápida (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Si prefieres usar Docker para Mongo (recomendado para pruebas locales):

```powershell
docker run -d -p 27017:27017 --name mongo mongo:6.0
```

---

## 📁 Variables obligatorias en `.env` (ejemplo)

El archivo `.env` en la raíz debe contener al menos:

```
DATA_PATH=data/bank-full.csv
OUTPUT_DIR=artifacts
CSV_SEP=;

MONGO_URI=mongodb://localhost:27017
MONGO_DB=bank-marketing
MONGO_TRAINING_COL=training_runs
UPLOAD_GRIDFS=true

# Opcionales (dejar vacío si no aplica)
POS_WEIGHT=
COST_FP=
COST_FN=
```

Notas:
- `MONGO_TRAINING_COL` define la colección donde se guardan las métricas (por defecto `training_runs`).
- `UPLOAD_GRIDFS=true` sube modelo y preprocesador a GridFS y deja los fs_id en el documento de la run.

---

## ▶️ Cómo ejecutar

Ejemplo básico (usa valores por defecto):

```powershell
& ".\.venv\Scripts\python.exe" ".\scripts\train.py" --data-path "data\bank-full.csv" --output-dir artifacts
```

Algunas opciones útiles (CLI):

- `--test-size FLOAT` (por defecto 0.2)
- `--random-state INT` (por defecto 42)
- `--optimize {f1,fbeta,precision,recall,cost}` (umbralización objetivo)
- `--min-precision FLOAT` (requerir precisión mínima al seleccionar umbral)
- `--resample {none,over,under,smote}` y `--resample-ratio FLOAT`
- `--drop-duration` eliminar la columna `duration` para evitar leakage
- `--upload-gridfs` subir artefactos a GridFS (controlado también por `.env`)

El pipeline hará:

1. Cargar y featurizar datos (ingeniería de variables optimizada).
2. Ajustar un modelo (si TensorFlow falla se usa MLPClassifier de sklearn).
3. Optimizar el umbral para maximizar la métrica objetivo (por ejemplo Average Precision).
4. Guardar artefactos en `artifacts/` y subirlos a GridFS (si está habilitado).
5. Insertar un documento completo en la colección configurada en Mongo con todos los `metrics`, `curves`, `training_params` y referencias a GridFS.

---

## 🔎 Persistencia en MongoDB

Al finalizar un run, el script crea un documento con (entre otros):

- `model_name`, `model_version`
- `training_params` (todos los flags y settings utilizados)
- `metrics` (accuracy, precision, recall, f1, roc_auc, average_precision, confusion_matrix, threshold, etc.)
- `curves` (ROC y PR downsampleadas)
- `artifact_fs_id_model` y `artifact_fs_id_preprocessor` (ObjectId de GridFS si `UPLOAD_GRIDFS=true`)
- `run_id`, `ts`

Colección por defecto: la definida en `MONGO_TRAINING_COL` (ej. `training_runs`).

Si no ves métricas en Mongo:

1. Verifica que Mongo está corriendo (ej. `docker ps` o MongoDB Compass).
2. Revisa los logs del script: ahora el repositorio imprime pasos detallados de conexión e inserción.
3. Comprueba `fs.files` y `fs.chunks` para ver los artefactos subidos por GridFS.

---

## ⚠️ Nota sobre TensorFlow en Windows / Python 3.12

Se ha detectado un error frecuente al importar TensorFlow en Windows con Python 3.12: ``ImportError: DLL load failed while importing _pywrap_tensorflow_internal``.

Opciones para solucionarlo o evitar el problema:

- Usar Python 3.10 o 3.11 en el entorno virtual (TensorFlow tiene binarios más estables para esas versiones).
- Instalar una build compatible (por ejemplo `tensorflow-cpu` específica) o configurar las dependencias C++ redistributables.
- Si no puedes resolverlo, el script cae de forma segura a un `MLPClassifier` de `scikit-learn` para que el pipeline complete y guarde métricas/artefactos.

---

## 🛠️ Depuración rápida

- Comprobar que la conexión a Mongo funciona:

```python
from pymongo import MongoClient
client = MongoClient("mongodb://localhost:27017", serverSelectionTimeoutMS=2000)
client.admin.command('ping')
```

- Revisar las últimas inserciones en la colección (mongo shell o Compass).

---

## � Objetivo de optimización

El repositorio está orientado a maximizar métricas relevantes (en particular Average Precision). Actualmente el fallback de sklearn reporta AP ≈ 0.59 en la configuración por defecto. Para alcanzar AP ≥ 0.80 hay dos caminos:

1. Conseguir que TensorFlow funcione en tu entorno y usar la arquitectura profunda (AdvancedNN) con más entrenamiento/hiperparámetros.
2. Seguir iterando sobre features, muestreo, calibración y ensembling con `scikit-learn` si TensorFlow no es viable.

Si quieres que nos centremos en subir AP a 0.80, indícame si prefieres que:

- intente arreglar TensorFlow en tu sistema (posible requerirá cambiar versión de Python o instalar redistribuibles), o
- mejore y tunee el pipeline usando solo `scikit-learn`/ensembles.

---

## Contribuciones y notas finales

Si añades cambios, por favor:

- Actualiza `requirements.txt` y documenta pasos especiales (por ejemplo, versiones de Python o instrucciones para Windows).
- Asegúrate de que `.env` contiene las variables de Mongo y que Mongo está accesible antes de ejecutar el entrenamiento (óptimo: usar Docker para Mongo local).

Gracias — sigo disponible para ajustar el README o automatizar la instalación de Mongo/TensorFlow si lo deseas.

