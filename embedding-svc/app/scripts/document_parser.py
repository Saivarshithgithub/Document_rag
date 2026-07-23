import os
import shutil
from services.embeddings_creator import create_embeddings
from config import settings
from config.logger import setup_logging, get_logger


setup_logging()
logger = get_logger("DocPullWorker")

def run_parser():
    """Scan folder, process PDFs, and exit."""
    logger.info("Starting scheduled document pull...")
    
    if not os.path.exists(settings.input_path):
        os.makedirs(settings.input_path)
        
    files = [f for f in os.listdir(settings.input_path) if f.lower().endswith('.pdf')]
    
    if not files:
        logger.info("No new PDFs found. Exiting.")
        return

    for file_name in files:
        full_path = os.path.join(settings.input_path, file_name)
        success = create_embeddings(full_path, file_name)
        
        if success:
            dest = os.path.join(settings.processed_path, file_name)
            os.makedirs(settings.processed_path, exist_ok=True)
            shutil.move(full_path, dest)
            logger.info(f"Processed and moved: {file_name}")

if __name__ == "__main__":
    run_parser()