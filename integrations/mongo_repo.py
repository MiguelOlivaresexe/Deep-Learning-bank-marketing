import os
import uuid
import datetime
from typing import Dict, Any, Optional
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI")
MONGO_DB = os.getenv("MONGO_DB")
# Default collection name if not provided
COL_TRAIN = os.getenv("MONGO_TRAINING_COL", "training_runs")

_client: Optional[MongoClient] = None
_coll = None

def _get_collection():
    global _client, _coll
    if not MONGO_URI or not MONGO_DB:
        raise RuntimeError("MONGO_URI and MONGO_DB must be set to use mongo_repo")
    if _client is None:
        _client = MongoClient(MONGO_URI)
    if _coll is None:
        db = _client[MONGO_DB]
        _coll = db[COL_TRAIN]
    return _coll


def save_training_run(doc: Dict[str, Any]) -> str:
    """Guarda el registro de entrenamiento en Mongo. OBLIGATORIO: Falla si Mongo no está configurado."""
    if not isinstance(doc, dict):
        raise TypeError("doc debe ser un dict")
    
    print("\n" + "=" * 80)
    print("[MONGO SAVE] INICIANDO GUARDADO DE TRAINING RUN")
    print("=" * 80)
    
    # OBLIGATORIO: Mongo debe estar configurado
    print(f"[MONGO SAVE] Verificando configuración...")
    print(f"[MONGO SAVE] MONGO_URI: {MONGO_URI if MONGO_URI else '❌ NO CONFIGURADO'}")
    print(f"[MONGO SAVE] MONGO_DB: {MONGO_DB if MONGO_DB else '❌ NO CONFIGURADO'}")
    print(f"[MONGO SAVE] MONGO_TRAINING_COL: {COL_TRAIN}")
    
    if not MONGO_URI or not MONGO_DB:
        error_msg = (
            "❌ ERROR CRÍTICO: Las variables de entorno MONGO_URI y MONGO_DB DEBEN estar configuradas.\n"
            "Todas las métricas y artefactos DEBEN guardarse en la base de datos Mongo.\n"
            "Por favor, configura .env con:\n"
            "  MONGO_URI=mongodb://localhost:27017\n"
            "  MONGO_DB=bank-marketing\n"
            "  MONGO_TRAINING_COL=training_runs"
        )
        print(error_msg)
        raise RuntimeError(error_msg)
    
    print(f"[MONGO SAVE] ✓ Configuración presente")
    
    try:
        print(f"[MONGO SAVE] Obteniendo colección de Mongo...")
        coll = _get_collection()
        print(f"[MONGO SAVE] ✓ Colección obtenida: {COL_TRAIN}")
    except Exception as e:
        error_msg = f"❌ ERROR: No se puede conectar a Mongo en {MONGO_URI}: {e}"
        print(error_msg)
        raise RuntimeError(error_msg)
    
    if "run_id" not in doc or not doc.get("run_id"):
        doc["run_id"] = str(uuid.uuid4())
    if "ts" not in doc or not doc.get("ts"):
        doc["ts"] = datetime.datetime.utcnow()
    
    print(f"[MONGO SAVE] Document keys: {list(doc.keys())}")
    print(f"[MONGO SAVE] Métricas presentes: {'metrics' in doc}")
    if 'metrics' in doc:
        print(f"[MONGO SAVE] Average Precision: {doc['metrics'].get('average_precision', 'N/A')}")
    
    try:
        print(f"[MONGO SAVE] Insertando documento en colección '{COL_TRAIN}'...")
        result = coll.insert_one(doc)
        print(f"\n" + "✓" * 80)
        print(f"✓ SUCCESS: Registro de entrenamiento guardado en Mongo")
        print(f"✓ Colección: {COL_TRAIN}")
        print(f"✓ Document ID: {result.inserted_id}")
        print(f"✓ Timestamp: {doc.get('ts')}")
        print(f"✓ Average Precision: {doc.get('metrics', {}).get('average_precision', 'N/A')}")
        print("✓" * 80 + "\n")
        return doc["run_id"]
    except Exception as e:
        error_msg = f"❌ ERROR al guardar en Mongo: {e}"
        print(error_msg)
        raise RuntimeError(error_msg)
