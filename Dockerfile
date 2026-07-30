FROM python:3.12-slim

WORKDIR /app

# Install dependencies first so this layer is cached unless
# requirements.txt actually changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY monitoring/ ./monitoring/
COPY training/ ./training/

# The container needs a trained model bundle to serve. Build one
# into the image by default; override MODEL_BUNDLE_PATH at runtime
# to mount a different bundle instead (see README).
RUN python -m training.train_torch

ENV DATABASE_URL="sqlite:///predictions.db"
ENV MODEL_BUNDLE_PATH="artifacts/model_bundle.pt"

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
