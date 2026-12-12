FROM python:3.12-slim

# Install LibreOffice (for accurate .docx -> .pdf layout & line numbers) and Poppler
RUN apt-get update && apt-get install -y --no-install-recommends \
    libreoffice-writer \
    fonts-dejavu-core \
    fonts-liberation \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY skill ./skill
COPY space ./space

RUN pip install --no-cache-dir -e ".[space]"

ENV GRADIO_SERVER_NAME=0.0.0.0
ENV PORT=7860
EXPOSE 7860

CMD ["python", "space/app.py"]
