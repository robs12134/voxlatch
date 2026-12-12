FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    espeak-ng \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY telegram_call_mcp ./telegram_call_mcp
COPY scripts ./scripts

RUN pip install --no-cache-dir .

ENV DAEMON_HOST=127.0.0.1 \
    DAEMON_PORT=8765 \
    STT_PROVIDER=cpu

ENTRYPOINT ["voxlatch-mcp"]
