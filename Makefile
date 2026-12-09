.PHONY: env synthetic baseline train deploy download-models verify-models results test test-full stress stress-rule defamation-test api all

CONFIG ?= configs/train_v16.yaml

env:
	python3 -m src.data.env_report

synthetic:
	python3 -m src.data.build_synthetic_v7

baseline:
	python3 -m src.models.run_baselines --config $(CONFIG)

train:
	python3 -m src.models.train_encoder_v16 --config $(CONFIG)

deploy:
	python3 -m src.models.deploy_v16 --config $(CONFIG)

download-models:
	@echo "Specify HF_REPO=<user/repo> or RELEASE_BASE_URL=<url>, e.g.:"
	@echo "  python3 scripts/download_checkpoints.py --hf-repo <user/repo>"
	@echo "  python3 scripts/download_checkpoints.py --release-base-url <url>"

verify-models:
	python3 scripts/download_checkpoints.py --verify

results:
	python3 -m src.show_results

test:
	python3 -m tests.test_criticism

test-full:
	python3 -m tests.test_criticism --full

stress:
	python3 -m tests.test_stress

stress-rule:
	python3 -m tests.test_stress --rule-only

defamation-test:
	python3 -m tests.test_defamation_multilingual

api:
	uvicorn src.api.app:app --host 0.0.0.0 --port 8000

all: env baseline test defamation-test
