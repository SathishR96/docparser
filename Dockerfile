# Same environment on any machine (Linux container; runs on Windows/macOS via Docker Desktop).
#   docker build -t doc2md .
#   docker run --rm -v "$PWD:/work" doc2md input.pdf -o out --backend none
#   (vLLM on the host: add --network host on Linux)
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        libreoffice-impress libreoffice-writer fonts-dejavu-core libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY doc2md ./doc2md
RUN pip install --no-cache-dir .

WORKDIR /work
ENTRYPOINT ["doc2md"]
