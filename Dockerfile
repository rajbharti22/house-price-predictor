FROM python:3.11-slim

WORKDIR /app

COPY src/api/requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY src/api/main.py src/api/inference.py src/api/schemas.py src/api/utils.py ./
COPY models/trained/house_price_model.pkl models/trained/preprocessor.pkl ./models/trained/

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
