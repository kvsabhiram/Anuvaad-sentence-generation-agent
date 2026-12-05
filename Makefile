# Anuvaad Forge -- common tasks. `make help` lists them.
#
# Override the interpreter to use a pipeline's own venv, e.g.
#   make demo-entities PY=sentence_generation/.venv/bin/python

PY ?= python3
# Absolute path of the interpreter, for targets that `cd` into a pipeline first.
PYABS := $(abspath $(shell command -v $(PY)))
GEN := sentence_generation
TRN := sentence_translation

.DEFAULT_GOAL := help
.PHONY: help check hygiene lint test demo-entities demo-chat

help: ## List the available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "} {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

check: hygiene lint test ## Everything CI runs

hygiene: ## Fail if data, logs, archives or credentials would be committed
	$(PY) scripts/check_repo_hygiene.py --verbose

lint: ## Static checks (syntax errors, undefined names, dead imports)
	ruff check .

test: ## Offline test suites -- no network, no credentials, no cost
	$(PY) -m pytest tests
	cd $(TRN) && GOOGLE_CLOUD_PROJECT=$${GOOGLE_CLOUD_PROJECT:-test-project} $(PYABS) tests/test_multilang.py

demo-entities: ## Free demo: preview the deterministic entity corpus (no credentials)
	cd $(GEN) && $(PYABS) main_entities.py --preview --limit 12

demo-chat: ## Free demo: preview chat seeds from the shipped samples (no credentials)
	cd $(GEN) && $(PYABS) main_chat.py --language hi-IN --preview \
		--general-csv ../examples/generation/chat_general_seeds.sample.csv \
		--offensive-csv ../examples/generation/chat_offensive_seeds.sample.csv
