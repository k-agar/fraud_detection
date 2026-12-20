.PHONY: install run test demo-data paysim-data train demo compose benchmark
install:
	python -m pip install -r requirements.txt
run:
	uvicorn fraud.api:app --host 127.0.0.1 --port 8000
test:
	python -m pytest -q
demo-data:
	python -m fraud.data generate --rows 50000
	python -m fraud.data features
paysim-data:
	python scripts/download_paysim.py
	python -m fraud.data paysim data/paysim_raw.csv
	python -m fraud.data features
train:
	python -m fraud.train --cap 400000 --source paysim
demo: demo-data
	python -m fraud.train --cap 20000 --source synthetic
compose:
	docker compose up --build
benchmark:
	python -m scripts.benchmark
