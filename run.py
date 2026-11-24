"""One-command launcher: builds data + model on first run, then starts the server."""
import uvicorn
from backend.app.config import ART_DIR

if __name__ == "__main__":
    if not (ART_DIR / "model.joblib").exists():
        from backend.ml import generate_data, train
        generate_data.main([])
        train.run()
    uvicorn.run("backend.app.main:app", host="127.0.0.1", port=8000)
