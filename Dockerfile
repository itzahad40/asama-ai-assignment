FROM node:20-alpine AS frontend-builder
WORKDIR /ui
COPY problem1-agent-network/frontend/package*.json ./
RUN npm install
COPY problem1-agent-network/frontend ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /workspace
COPY problem1-agent-network/requirements.txt ./problem1-agent-network/requirements.txt
RUN pip install --no-cache-dir -r problem1-agent-network/requirements.txt

COPY problem1-agent-network ./problem1-agent-network
COPY problem2-linux-hw-assistant ./problem2-linux-hw-assistant
COPY --from=frontend-builder /app/static ./problem1-agent-network/app/static

RUN mkdir -p /workspace/problem1-agent-network/data && chmod 777 /workspace/problem1-agent-network/data

ENV PYTHONPATH=/workspace/problem1-agent-network:/workspace/problem2-linux-hw-assistant/src
ENV PORT=8000
EXPOSE 8000

CMD ["sh", "-c", "cd /workspace/problem1-agent-network && uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
