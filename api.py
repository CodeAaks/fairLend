from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import threading
import joblib
from fastapi import FastAPI
import pandas as pd
from pydantic import BaseModel, Field

ARTIFACTS_PATH = Path("artifacts") / "model.joblib"
DB_PATH = Path("artifacts") / "fairlend_audit.db"

app = FastAPI(title="FairLend API", version="1.0.0")

_bundle = None
_db_lock = threading.Lock()


def get_bundle() -> dict:
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(ARTIFACTS_PATH)
    return _bundle


def init_db(db_path: Path = DB_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path, check_same_thread=False) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                repayment_probability REAL NOT NULL,
                threshold REAL NOT NULL,
                approved INTEGER NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.commit()


def log_decision(prob: float, threshold: float, approved: bool, payload: dict, db_path: Path = DB_PATH) -> int:
    init_db(db_path)
    row_json = pd.Series([payload]).to_json(orient="records")[1:-1]
    with _db_lock:
        with sqlite3.connect(db_path, check_same_thread=False) as conn:
            cur = conn.execute(
                """
                INSERT INTO decisions (created_at, repayment_probability, threshold, approved, payload_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(timezone.utc).isoformat(),
                    float(prob),
                    float(threshold),
                    int(approved),
                    row_json,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)


class ScoreRequest(BaseModel):
    applicant: dict = Field(default_factory=dict)
    threshold: float = 0.50
    persist: bool = True


@app.on_event("startup")
def on_startup() -> None:
    get_bundle()
    init_db()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/score")
def score_application(req: ScoreRequest) -> dict:
    bundle = get_bundle()
    pipeline = bundle["pipeline"]
    feature_cols = bundle["feature_cols"]
    defaults = bundle["defaults"]

    clean_row = {col: req.applicant.get(col, defaults.get(col)) for col in feature_cols}
    X_df = pd.DataFrame([clean_row], columns=feature_cols)
    prob = float(pipeline.predict_proba(X_df)[:, 1][0])
    approved = prob >= req.threshold

    record_id = None
    if req.persist:
        record_id = log_decision(prob, req.threshold, approved, clean_row)

    return {
        "record_id": record_id,
        "repayment_probability": round(prob, 4),
        "threshold": req.threshold,
        "approved": approved,
    }


@app.get("/audit/count")
def audit_count() -> dict:
    init_db()
    with _db_lock:
        with sqlite3.connect(DB_PATH, check_same_thread=False) as conn:
            total = conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0]
    return {"total_decisions": int(total)}