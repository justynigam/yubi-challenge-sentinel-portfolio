FROM python:3.12.8-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.5.29 /uv /uvx /bin/

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY config/ config/
COPY src/ src/

CMD ["uv", "run", "--no-dev", "python", "-m", "src.cli", "run"]
