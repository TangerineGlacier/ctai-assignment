# prefixadv

Adversarial stress-testing of prefix-cache eviction policies against an exact offline optimum.
CTAI group project; the build plan is in `docs/`.

## Setup

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[dev]"
make check
```
