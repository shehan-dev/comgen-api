# enterprise-comment-api

This project provides an API for generating and/or retrieving code comments
for enterprise codebases using a fine-tuned CodeT5 + LoRA model and a
document retrieval index.

## Project structure

- `app/`
  - `main.py`: Entry point for the API service.
  - `model.py`: Model loading and inference utilities.
  - `retrieval.py`: Document retrieval and indexing helpers.
  - `schemas.py`: Pydantic (or similar) request/response models.
- `models/codet5_lora_finetuned/`: Directory to store the fine-tuned model and LoRA weights.
- `data/`
  - `accounts_docs.index`: Document index used for retrieval.
  - `metadata.json`: Metadata associated with indexed documents.

## Setup

```bash
cd C:\SLIIT\MSC\2nd Year\Research\enterprise-comment-api
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Next steps

- Implement the actual API (e.g. using FastAPI) in `app/main.py`.
- Add real model loading in `app/model.py`.
- Implement retrieval logic in `app/retrieval.py`.
- Flesh out schemas in `app/schemas.py` as your API evolves.

