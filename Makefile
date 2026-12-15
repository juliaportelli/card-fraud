# The pipeline as a program (Session 05). Every target is a command you can
# also run by hand. Recipes must start with a TAB, not spaces.
# One version, in one place: pyproject.toml. Everything else reads it.
VERSION := $(shell python -c "import tomllib; print(tomllib.load(open('pyproject.toml', 'rb'))['project']['version'])")
IMAGE ?= card-fraud-api
# Each image also carries the commit it was built from, so a tag is never
# reused for different code.
GIT_SHA := $(shell git rev-parse --short HEAD 2>/dev/null || echo nogit)
SOURCE ?=
LABELS := $(if $(SOURCE),--label org.opencontainers.image.source=$(SOURCE))
GATE_SPLIT ?= holdout
V ?=

.PHONY: install lint test validate gate build up train register champion drift holdout version publish ci

install:
	python -m pip install -r requirements-dev.txt
	python -m pip install -e ".[dev]"

lint:
	ruff check src tests benchmarks

test:
	pytest -q

validate:
	card-fraud-validate

gate:
	card-fraud-gate --split $(GATE_SPLIT)

build:
	docker build --build-arg APP_VERSION=$(VERSION) -t $(IMAGE):$(VERSION) -t $(IMAGE):$(VERSION)-$(GIT_SHA) $(LABELS) .

up:
	APP_VERSION=$(VERSION) docker compose up -d --build

# Session 06: train and record a run; register it only if it passed the gate
# and came from committed code.
train:
	card-fraud-train

register: train
	card-fraud-registry register

# Rollback (or promotion): move the champion alias, then restart the API,
# which loads the champion at start-up. Usage: make champion V=1
champion:
	@test -n "$(V)" || (echo "Usage: make champion V=<version>"; exit 1)
	card-fraud-registry alias champion $(V)
	docker compose restart card-fraud-api

drift:
	card-fraud-drift

holdout:
	card-fraud-holdout check

version:
	@echo $(VERSION)

publish:
	docker push $(IMAGE):$(VERSION)
	docker push $(IMAGE):$(VERSION)-$(GIT_SHA)

# The whole pipeline, in order. make stops at the first command that exits non-zero.
ci: lint test validate gate build
