from datetime import datetime, timezone
from pathlib import Path
import json
import pandas as pd

DEFAULT_AUDIT_PATH = Path("artifacts") / "audit_log.jsonl"


def append_audit_record(record: dict, path: Path = DEFAULT_AUDIT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = dict(record)
    entry.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=True) + "\n")


def load_audit_records(path: Path = DEFAULT_AUDIT_PATH) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def records_to_summary_df(records: list[dict]) -> pd.DataFrame:
    flat_rows = []
    for idx, r in enumerate(reversed(records), start=1):
        inputs = r.get("applicant_inputs", {})
        reasons = r.get("top_reasons", [])
        flat_rows.append({
            "#": len(records) - idx + 1,
            "Timestamp (UTC)": r.get("timestamp", "")[:19].replace("T", " "),
            "Model": r.get("model_version", ""),
            "Decision": r.get("decision", ""),
            "Repayment Prob": f"{float(r.get('repayment_probability', 0.0)):.1%}",
            "Threshold": f"{float(r.get('threshold', 0.5)):.0%}",
            "Loan Amount": inputs.get("credit_amount", ""),
            "Duration (mo)": inputs.get("duration", ""),
            "Top Reason": reasons[0] if reasons else "",
        })
    return pd.DataFrame(flat_rows)
