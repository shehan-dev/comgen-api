# Enterprise Comment API (comgen-api)

FastAPI service that generates enterprise code comments using a fine-tuned **CodeT5 + LoRA** model and **RAG** over ERPNext accounting documentation (FAISS + Sentence-BERT).

Repository: [github.com/shehan-dev/comgen-api](https://github.com/shehan-dev/comgen-api)

## Project structure

```
app/
  app.py          # FastAPI routes (/generate_comment, /documents)
  indexing.py     # Chunking, embedding, FAISS append logic
  paths.py        # DATA_DIR and related paths
data/
  accounts_docs.index
  metadata.json
  enterprise_accounting_docs/accounting/*.md
models/
  codet5_lora_finetuned/   # LoRA adapter (include adapter weights in git/LFS)
requirements.txt
Dockerfile                  # Hugging Face Spaces (port 7860)
entrypoint.sh               # Seeds /data on first run for persistent uploads
test_api.py
```

## Prerequisites

- Python 3.10+
- Fine-tuned LoRA weights under `models/codet5_lora_finetuned/` (e.g. `adapter_model.safetensors`)
- FAISS index and metadata under `data/`

## Local setup

```bash
cd enterprise-comment-api
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
```

Run the API (default `DATA_DIR=data`):

```bash
uvicorn app.app:app --host 127.0.0.1 --port 8000
```

- Swagger UI: http://127.0.0.1:8000/docs  
- Health check: first request after startup may be slow while models load.

### API endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/generate_comment` | JSON `{"code": "..."}` → comment + RAG context |
| `POST` | `/documents` | Multipart: `file` (.md), optional `category` (default `accounting`) |

Example — upload Markdown:

```bash
curl -X POST "http://127.0.0.1:8000/documents" \
  -F "file=@my_doc.md" \
  -F "category=accounting"
```

## Deploy on Hugging Face Spaces (free CPU)

[Hugging Face Spaces](https://huggingface.co/spaces) supports Docker apps and provides **persistent `/data`** storage—required so uploaded documents and the updated FAISS index survive restarts.

### 1. Prepare the repository

1. Push this project to GitHub (including `data/` and full `models/codet5_lora_finetuned/` weights).
2. If adapter files are large (>50 MB), use [Git LFS](https://git-lfs.github.com/) for `models/`.

### 2. Create the Space

1. Go to [huggingface.co/new-space](https://huggingface.co/new-space).
2. **Space SDK**: **Docker**
3. **Hardware**: **CPU basic** (free)
4. Connect the GitHub repo `shehan-dev/comgen-api` (or upload files manually).

HF will detect the root `Dockerfile` and build the Space.

### 3. Port and URLs

The container listens on **`PORT` (default `7860`)**, as required by Spaces.

- API docs: `https://<your-username>-<space-name>.hf.space/docs`
- Example: `https://YOUR_USER-comgen-api.hf.space/generate_comment`

### 4. Environment variables (optional)

Set these under **Space → Settings → Variables and secrets** if needed:

| Variable | Default | Purpose |
|----------|---------|---------|
| `DATA_DIR` | `/data` | Persistent FAISS index, metadata, uploaded `.md` files |
| `PORT` | `7860` | HTTP port (leave as-is for Spaces) |
| `LORA_PATH` | `models/codet5_lora_finetuned` | Path to LoRA adapter inside the image |
| `TRANSFORMERS_CACHE` | `/data/.cache/huggingface` | Cache for `Salesforce/codet5-small` download |
| `SENTENCE_TRANSFORMERS_HOME` | `/data/.cache/sentence-transformers` | Cache for `all-MiniLM-L6-v2` |
| `HF_TOKEN` | — | Only if loading **private** models from the Hub |

On first boot, `entrypoint.sh` copies bundled `data/` into `/data` if `metadata.json` is missing. After that, **`POST /documents`** updates files under `/data` and they persist across Space restarts (until you change `DATA_DIR` or wipe the volume).

### 5. First deploy notes

- **Build time**: installing PyTorch and dependencies can take several minutes.
- **Cold start**: the Space may sleep when idle; the first request after sleep waits for models to load.
- **Memory**: use **CPU basic** (16 GB RAM). If the build fails, confirm LoRA weights are in the repo and not gitignored.
- **Redeploy**: pushing a new Docker image does **not** delete `/data`; uploaded docs remain unless you reset the Space storage.

### 6. Test the deployed Space

```bash
curl -X POST "https://YOUR_USER-comgen-api.hf.space/generate_comment" \
  -H "Content-Type: application/json" \
  -d "{\"code\": \"def validate_fiscal_year(date, company):\\n    pass\"}"
```

```bash
curl -X POST "https://YOUR_USER-comgen-api.hf.space/documents" \
  -F "file=@bank_reconciliation.md" \
  -F "category=accounting"
```

## Docker (local smoke test)

```bash
docker build -t comgen-api .
docker run --rm -p 7860:7860 -v comgen-data:/data comgen-api
```

Open http://localhost:7860/docs

## License

Add your license here if applicable.
