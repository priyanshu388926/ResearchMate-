FROM python:3.13-slim

RUN pip install --no-cache-dir uv==0.11.32
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_NO_CACHE=1 PATH="/app/.venv/bin:$PATH"

# Dependencies first, so code changes do not reinstall them.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --extra ml

COPY . .
RUN uv sync --frozen --no-dev --extra ml

# Volumes mounted here take over this ownership, so the app can write to them.
RUN useradd --system --uid 10001 app && mkdir -p /data/files /models && chown -R app /data /models
ENV HF_HOME=/models
USER app
EXPOSE 8000
CMD ["uvicorn", "researchmate.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
