# prefixadv

Adversarial stress-testing of prefix-cache eviction policies against an exact offline optimum.
CTAI group project; the build plan is in `docs/`.

## Setup

`make setup` creates the venv, fetches and verifies the traces, and builds PrefixSim;
see `docs/setup.md` for prerequisites and options. Then:

```bash
source .venv/bin/activate
make check
```
