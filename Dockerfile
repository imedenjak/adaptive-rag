FROM python:3.12-slim

WORKDIR /app

ENV PYTHONPATH=/app

COPY pyproject.toml .
# Optional extras, e.g. EXTRAS="[debug]" (see docker-compose.debug.yml)
ARG EXTRAS=""
RUN pip install --no-cache-dir ".${EXTRAS}"

COPY . .

EXPOSE 8501

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
