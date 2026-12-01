FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE ./
COPY config ./config
COPY src ./src

RUN pip install --no-cache-dir -e ".[data]"

EXPOSE 8000

VOLUME ["/root/.localmesh"]

CMD ["localmesh", "serve", "--real", "--host", "0.0.0.0", "--port", "8000"]
