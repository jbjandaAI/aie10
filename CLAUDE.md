# Dev environment

- `uv` is installed. Run Python with project deps via:
  `uv run --with-requirements requirements.txt python -c "..."`
  Or launch the app with:
  `uv run --with-requirements requirements.txt streamlit run Home.py`
- Plain `python` / `python3` will not have numpy, sklearn, streamlit, etc. on PATH — always go through `uv run`.
