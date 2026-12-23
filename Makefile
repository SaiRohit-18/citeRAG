.PHONY: install ingest serve ui test lint eval eval-judge docker

install:
	pip install -r requirements-dev.txt

ingest:
	python -m scripts.ingest data/sample --reset

serve:
	uvicorn citerag.api:app --reload

ui:
	streamlit run ui/app.py

test:
	pytest -q

lint:
	ruff check .

eval:
	python -m scripts.evaluate

eval-judge:
	python -m scripts.evaluate --judge

docker:
	docker compose up --build
