## core
# variables
# This is the only makefile and it owns no logic. Each target hands off to moon, which runs the project tasks defined
# in apps/*/moon.yml and plugins/*/moon.yml.
# Variables given on the command line (TAG=..., ENV=..., ARGS=...) reach the tasks through the environment.
# Tool versions (moon, uv) are in .prototools: run `proto install` once.
MOON := moon

# phony targets
.PHONY: check test setup down restart clean help \
	api-check api-check-ci api-test api-run api-up api-down api-build api-build-prod api-restart api-ps api-logs \
	api-migrate api-install api-install-dev api-export api-clean-all api-clean-volumes api-clean-host \
	sdk-sync sdk-check sdk-check-ci sdk-test \
	engine-sync engine-check engine-check-ci engine-test \
	media-sync media-check media-check-ci media-test \
	image-sync image-check image-check-ci image-test \
	web-sync web-check web-check-ci web-test \
	memory-sync memory-check memory-check-ci memory-test \
	format-sync format-check format-check-ci format-test \
	lsp-sync lsp-check lsp-check-ci lsp-test \
	workflows-sync workflows-check workflows-check-ci workflows-test \
	cli-sync cli-install cli-check cli-check-ci cli-test cli-run cli-eval cli-image-eval cli-uninstall cli-clean

## all apps
check: # Lint + typecheck every app
	$(MOON) run api:check sdk:check engine:check media:check image:check web:check memory:check format:check lsp:check workflows:check cli:check

test: # Run the API, SDK, engine, media plugin, image plugin, web plugin, memory plugin, format plugin, lsp plugin, workflows plugin and CLI test suites
	$(MOON) run api:test sdk:test engine:test media:test image:test web:test memory:test format:test lsp:test workflows:test cli:test

setup: # Run API migrations (containers must be up)
	$(MOON) run api:migrate

down: api-down # Remove the API containers

restart: # Rebuild + restart the API containers
	$(MOON) run api:restart

clean: # Remove the project's volumes (db)
	$(MOON) run api:clean-volumes

## api — delegates to apps/api/moon.yml
api-check: # Lint + typecheck the API
	$(MOON) run api:check

api-check-ci: # Lint + typecheck the API without fixing anything (what CI runs)
	$(MOON) run api:check-ci

api-test: # Run the API test suite
	$(MOON) run api:test

api-run: # Run the API dev server on the host
	$(MOON) run api:run

api-up: # Start the API and database containers
	$(MOON) run api:up

api-down: # Remove the API containers
	$(MOON) run api:down

api-build: # Build the API Docker images
	$(MOON) run api:build

api-build-prod: # Build the prod API image (TAG=<repository>:<tag> optional)
	$(MOON) run api:build-prod

api-restart: # Stop, rebuild, and start the API containers
	$(MOON) run api:restart

api-ps: # List the API containers
	$(MOON) run api:ps

api-logs: # Follow the API container logs
	$(MOON) run api:logs

api-migrate: # Run database migrations
	$(MOON) run api:migrate

api-install: # Install API dependencies
	$(MOON) run api:install

api-install-dev: # Add the API development dependencies (ruff, ty)
	$(MOON) run api:install-dev

api-export: # Export requirements.txt
	$(MOON) run api:export

api-clean-all: # Stop containers, remove volumes and images
	$(MOON) run api:clean-all

api-clean-volumes: # Remove the project's volumes (db)
	$(MOON) run api:clean-volumes

api-clean-host: # Prune all unused Docker data on the host
	$(MOON) run api:clean-host

## sdk — delegates to packages/py/sdk/moon.yml
sdk-sync: # Install the SDK dependencies into packages/py/sdk/.venv
	$(MOON) run sdk:sync

sdk-check: # Lint + typecheck the SDK
	$(MOON) run sdk:check

sdk-check-ci: # Lint + typecheck the SDK without fixing anything (what CI runs)
	$(MOON) run sdk:check-ci

sdk-test: # Run the SDK test suite
	$(MOON) run sdk:test

## engine — delegates to packages/py/engine/moon.yml
engine-sync: # Install the engine dependencies into packages/py/engine/.venv
	$(MOON) run engine:sync

engine-check: # Lint + typecheck engine
	$(MOON) run engine:check

engine-check-ci: # Lint + typecheck engine without fixing anything (what CI runs)
	$(MOON) run engine:check-ci

engine-test: # Run the engine test suite
	$(MOON) run engine:test

## media plugin — delegates to plugins/media/moon.yml
media-sync: # Install the media plugin dependencies into plugins/media/.venv
	$(MOON) run media:sync

media-check: # Lint + typecheck the media plugin
	$(MOON) run media:check

media-check-ci: # Lint + typecheck the media plugin without fixing anything (what CI runs)
	$(MOON) run media:check-ci

media-test: # Run the media plugin test suite
	$(MOON) run media:test

## image plugin — delegates to plugins/image/moon.yml
image-sync: # Install the image plugin dependencies into plugins/image/.venv
	$(MOON) run image:sync

image-check: # Lint + typecheck the image plugin
	$(MOON) run image:check

image-check-ci: # Lint + typecheck the image plugin without fixing anything (what CI runs)
	$(MOON) run image:check-ci

image-test: # Run the image plugin test suite
	$(MOON) run image:test

## web plugin — delegates to plugins/web/moon.yml
web-sync: # Install the web plugin dependencies into plugins/web/.venv
	$(MOON) run web:sync

web-check: # Lint + typecheck the web plugin
	$(MOON) run web:check

web-check-ci: # Lint + typecheck the web plugin without fixing anything (what CI runs)
	$(MOON) run web:check-ci

web-test: # Run the web plugin test suite
	$(MOON) run web:test

## memory plugin — delegates to plugins/memory/moon.yml
memory-sync: # Install the memory plugin dependencies into plugins/memory/.venv
	$(MOON) run memory:sync

memory-check: # Lint + typecheck the memory plugin
	$(MOON) run memory:check

memory-check-ci: # Lint + typecheck the memory plugin without fixing anything (what CI runs)
	$(MOON) run memory:check-ci

memory-test: # Run the memory plugin test suite
	$(MOON) run memory:test

## format plugin — delegates to plugins/format/moon.yml
format-sync: # Install the format plugin dependencies into plugins/format/.venv
	$(MOON) run format:sync

format-check: # Lint + typecheck the format plugin
	$(MOON) run format:check

format-check-ci: # Lint + typecheck the format plugin without fixing anything (what CI runs)
	$(MOON) run format:check-ci

format-test: # Run the format plugin test suite
	$(MOON) run format:test

## lsp plugin — delegates to plugins/lsp/moon.yml
lsp-sync: # Install the lsp plugin dependencies into plugins/lsp/.venv
	$(MOON) run lsp:sync

lsp-check: # Lint + typecheck the lsp plugin
	$(MOON) run lsp:check

lsp-check-ci: # Lint + typecheck the lsp plugin without fixing anything (what CI runs)
	$(MOON) run lsp:check-ci

lsp-test: # Run the lsp plugin test suite
	$(MOON) run lsp:test

## workflows plugin — delegates to plugins/workflows/moon.yml
workflows-sync: # Install the workflows plugin dependencies into plugins/workflows/.venv
	$(MOON) run workflows:sync

workflows-check: # Lint + typecheck the workflows plugin
	$(MOON) run workflows:check

workflows-check-ci: # Lint + typecheck the workflows plugin without fixing anything (what CI runs)
	$(MOON) run workflows:check-ci

workflows-test: # Run the workflows plugin test suite
	$(MOON) run workflows:test

## cli — delegates to apps/cli/moon.yml
cli-sync: # Install the CLI dependencies into apps/cli/.venv
	$(MOON) run cli:sync

cli-install: # Install the agent command on your PATH (with the image and media extras on Apple Silicon)
	$(MOON) run cli:install

cli-check: # Lint + typecheck the CLI
	$(MOON) run cli:check

cli-check-ci: # Lint + typecheck the CLI without fixing anything (what CI runs)
	$(MOON) run cli:check-ci

cli-test: # Run the CLI test suite
	$(MOON) run cli:test

cli-run: # Run the CLI, e.g. make cli-run ARGS="health check"
	$(MOON) run cli:run -- $(ARGS)

cli-eval: # Run the real-model smoke test (needs Ollama), e.g. make cli-eval EVAL_RUNS=1
	$(MOON) run cli:eval

cli-image-eval: # Run the real image-model smoke test (Apple Silicon + image extra; IMAGE_EVAL_CASES, IMAGE_EVAL_DOWNLOAD, IMAGE_EVAL_KEEP)
	$(MOON) run cli:image-eval

cli-uninstall: # Remove the installed agent command
	$(MOON) run cli:uninstall

cli-clean: # Remove the CLI's Python caches
	$(MOON) run cli:clean


# help
help:
	@grep -E '^[a-zA-Z_-]+:.*?#' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?#"}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'
