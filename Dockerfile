FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt requirements-llm.txt ./
RUN pip install --no-cache-dir -r requirements-llm.txt

COPY . .

ENV PORT=8000 API_URL=http://localhost:8000
EXPOSE 8000 8501

# API in the background, Streamlit UI in the foreground.
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT} & streamlit run ui/app.py --server.port 8501 --server.address 0.0.0.0"]
