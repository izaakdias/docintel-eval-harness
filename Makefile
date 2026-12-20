PY ?= .venv/bin/python
DOCINTEL ?= .venv/bin/docintel
CORPUS ?= data/corpus
RESULTS ?= results

.PHONY: venv install test demo eval rag report serve clean

venv:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	$(MAKE) install

install:
	.venv/bin/pip install -e ".[dev]"

test:
	$(PY) -m pytest -q

demo:
	$(DOCINTEL) demo --out-dir demo_out

eval:
	$(DOCINTEL) generate --out $(CORPUS) --per-type 5 --manual-pages 400
	$(DOCINTEL) eval --corpus $(CORPUS) --extractor v0_naive --ocr none --out $(RESULTS)/eval_v0.json
	$(DOCINTEL) eval --corpus $(CORPUS) --extractor v1_grounded --ocr auto --out $(RESULTS)/eval_v1.json
	$(DOCINTEL) compare --baseline $(RESULTS)/eval_v0.json --candidate $(RESULTS)/eval_v1.json --out $(RESULTS)/comparison.json
	$(DOCINTEL) gate --candidate $(RESULTS)/eval_v1.json --baseline $(RESULTS)/eval_v0.json --out $(RESULTS)/gate.json

rag:
	$(DOCINTEL) rag-eval --corpus $(CORPUS) --out $(RESULTS)/rag.json

report:
	$(DOCINTEL) report --results-dir $(RESULTS) --html docs/report.html --md $(RESULTS)/summary.md

serve:
	$(DOCINTEL) serve --host 127.0.0.1 --port 8000

clean:
	rm -rf demo_out data/corpus .pytest_cache
