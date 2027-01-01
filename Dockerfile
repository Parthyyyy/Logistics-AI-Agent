FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 LIBRARY_DIR=/app/data
WORKDIR /app
COPY requirements.txt .
# The processor-only build of PyTorch is far smaller than the default one.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
COPY app.py agent.py library.py ./
COPY sample/ sample/
RUN useradd --create-home --uid 1000 appuser && mkdir data && chown 1000:1000 data
USER 1000
VOLUME /app/data
EXPOSE 8501
HEALTHCHECK CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)"]
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.headless=true"]
