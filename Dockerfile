FROM python:3.12-slim
WORKDIR /app
RUN useradd --create-home --uid 10001 agent && mkdir -p /data /workspace && chown agent /data /workspace
# the lock file holds the versions the tests ran with
COPY requirements.lock ./
RUN pip install --no-cache-dir -r requirements.lock
COPY pyproject.toml README.md ./
COPY agentcore ./agentcore
COPY mcp_servers ./mcp_servers
RUN pip install --no-cache-dir --no-deps .
USER agent
ENV HOST=0.0.0.0 PORT=8000 AGENTCORE_DATA_DIR=/data AGENTCORE_WORKSPACE=/workspace
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=15s CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/readyz', timeout=2)"]
CMD ["python", "-m", "agentcore"]
