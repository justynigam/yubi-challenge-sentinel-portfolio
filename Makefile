.PHONY: run test lint docker-run

run:
	uv run python -m src.cli run

test:
	uv run pytest -v

lint:
	uv run ruff check src tests

docker-run:
	docker build -t yubi-p5 .
	docker run --rm yubi-p5
