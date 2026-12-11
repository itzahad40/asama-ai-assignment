FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    util-linux \
    procps \
    pciutils \
    dmidecode \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt pyproject.toml ./
COPY src ./src
COPY fixtures ./fixtures

RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir --no-deps -e .

# Create non-root user to demonstrate least-privilege operation
RUN useradd -m -s /bin/bash hwuser
USER hwuser

ENTRYPOINT ["hw-qa"]
CMD ["capabilities"]
