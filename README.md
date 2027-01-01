# Questionnaire structure across countries

How much of a questionnaire's correlation structure follows from item wording, how much is shared across countries, and can language models reproduce it?

![Study overview](docs/overview.png)

## Quick start

Python 3.11 or later. The demo uses synthetic data.

```
pip install -r requirements.txt
python examples/make_demo.py
python -m qstruct decompose --config config/example.toml
python -m qstruct measurement-error --config config/example.toml
python -m qstruct alignment --config config/example.toml
```

## Code

- `decomposition.py`: R² gains from item content and from other countries
- `measurement_error.py`: simulation of error in the text measures
- `alignment.py`: agreement between human and model responses
- `data.py`: cleaning and input files

To use your own data, copy `config/example.toml` and follow its comments. This is a partial release; text measures and model responses are supplied as inputs.
