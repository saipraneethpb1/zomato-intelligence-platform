FROM python:3.12-slim

WORKDIR /app

# Install Python dependencies first so Docker caches the dependency layer
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Copy application code, feature modules, guardrails, prompts, models, and lookup data
COPY app/ ./app/
COPY src/ ./src/
COPY guardrails/ ./guardrails/
COPY mlops/ ./mlops/
COPY models/ ./models/
COPY prompts/ ./prompts/
COPY data/restaurants.csv ./data/restaurants.csv
COPY data/help_center.json ./data/help_center.json

ENV PYTHONPATH=/app

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
