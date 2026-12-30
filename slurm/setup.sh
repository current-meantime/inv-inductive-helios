#!/bin/bash
# Run inside an approved GH200 allocation after the private bootstrap transfer.
source slurm/env.sh
command -v uv || { echo 'Stage a native uv binary in private/tooling/bin first' >&2; exit 1; }
command -v zstd || { echo 'Stage zstd on PATH before commissioning' >&2; exit 1; }
uv sync --frozen --python "$(command -v python3)" --no-install-project
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m M12.extension_tests
.venv/bin/python -m M12.lora
