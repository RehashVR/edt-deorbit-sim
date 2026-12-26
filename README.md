# edt-deorbit-sim

Early-stage screening simulator for electrodynamic tether (EDT) deorbit of
LEO spacecraft. Day 1 provides physical/regulatory constants, tether and
ionosphere screening defaults, and Pydantic v2 mission configuration
loading from YAML.

## Quickstart

```bash
# Create the virtual environment and install dependencies
uv sync

# Run the test suite
uv run pytest

# Lint the project
uv run ruff check .

# Load the default baseline mission config
uv run python -c "
from edt_deorbit_sim.config import MissionConfig
cfg = MissionConfig.from_yaml('configs/default_bare_edt_leo.yaml')
print(cfg.mission_name, cfg.spacecraft.mass_kg, 'kg')
"
```

The default baseline (`configs/default_bare_edt_leo.yaml`) is a 1200 kg
high-LEO upper stage at 1000 km / 74 deg deorbiting with a 2000 m x 20 mm
x 50 um bare aluminum tape tether, screened against the FCC 5-year and
legacy IADC 25-year disposal guidelines.

## License

MIT License
