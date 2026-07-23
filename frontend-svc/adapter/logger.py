import logging
from config import config
from datetime import datetime

# Set up Standard Application Logger 
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL, logging.INFO),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("DocumentRAGAdapter")

# Set up Audit Logger 
audit_logger = logging.getLogger("AuditLogger")
audit_logger.setLevel(logging.INFO)
audit_logger.propagate = False # Prevent double-logging to the main logger

# Stream Handler (Outputs directly to kubectl logs)
stream_handler = logging.StreamHandler()
stream_handler.setFormatter(logging.Formatter("%(message)s"))
audit_logger.addHandler(stream_handler)

def log_audit(payload: dict, response: str):
    """Writes interactions to the audit log safely via standard output."""    
    audit_text = (
        "\n" + "=" * 60 + "\n" +
        f"Timestamp  : {datetime.now().isoformat()}\n" +
        f"Task Type  : {payload.get('task_type', 'N/A')}\n" +
        f"User ID    : {payload.get('user_id', 'N/A')}\n" +
        f"Chat ID    : {payload.get('chat_id', 'N/A')}\n" +
        f"message ID : {payload.get('request_id', 'N/A')}\n" +
        f"Prompt     : {payload.get('prompt', 'N/A')}\n" +
        f"Response   : {response}\n" +
        "=" * 60
    )
    
    audit_logger.info(audit_text)