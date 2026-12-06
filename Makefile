.PHONY: sync test run benchmark tournament ui docker-build docker-run

sync:
	uv sync --frozen

test:
	uv run pytest -q

run:
	uv run mm-agent run

benchmark:
	uv run mm-agent benchmark

tournament:
	uv run mm-agent tournament

ui:
	uv run mm-agent serve --host 0.0.0.0 --port 8000

docker-build:
	docker build -t yubi-mm-agent .

docker-run:
	docker run --rm yubi-mm-agent
