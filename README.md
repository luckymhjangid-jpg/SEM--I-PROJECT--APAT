# A-PAT | AI Image Forensics

A-PAT helps you investigate whether an image may be AI-generated. Upload an image, review the detector scores, and inspect heatmaps to see which regions influenced the analysis. A high score alone cannot establish who created an image or how it was made.

## Scan an image

1. Open the website and sign in or register.
2. Choose a JPEG, PNG or WebP file up to 10 MiB and 30 megapixels. Neither side can exceed 16,384 pixels.
3. Run the scan. Review the verdict and confidence alongside the forensic maps.
4. Request deeper attribution for a closer look at the model response. Export a PDF if you need a copy of the report.

## Technology stack

| Layer | Tools | Responsibility |
| --- | --- | --- |
| Browser | HTML, CSS, JavaScript | Uploads, scan progress, heatmaps and PDF export |
| API | Python, FastAPI, Uvicorn | Authentication, input validation and access to scan results |
| Analysis | Pillow, NumPy, PyTorch, Transformers, ONNX Runtime | Image processing and model inference |
| Storage | MySQL | Accounts, image hashes and scan metadata |

## Run locally

Use Python 3.11 through 3.14, [uv](https://docs.astral.sh/uv/) and MySQL. Run these commands in PowerShell from the repository root. The first sync downloads the inference libraries and can use several gigabytes of disk space.

```powershell
uv sync --locked
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

### Database setup

For a new installation, follow the [MySQL setup guide](docs/database.md). If you already have a database, compare its columns with the schema before starting. Set the database values in your private `.env` file. Keep it out of Git.

Password recovery also requires `SENDER_EMAIL` and `SENDER_APP_PASSWORD` for Gmail SMTP.

### Start the server

```powershell
uv run --locked python -m uvicorn main:app --app-dir app
```

Open [A-PAT](http://127.0.0.1:8000/) or check [API health](http://127.0.0.1:8000/api/health). The first scan may take longer while model weights download. Once the models are cached, set `$env:APAT_OFFLINE = "true"` before launching to disable Hugging Face network checks.

## Automated checks

GitHub Actions checks Python and JavaScript on pushes and pull requests. Seven upload tests generate small images in memory and verify supported formats, metadata, file names and rejection of invalid input. They run without a database or model downloads.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for the lightweight checks and pull request process. The locked environment in `pyproject.toml` and `uv.lock` is the reference for this guide.

## Project guide

| File | Purpose |
| --- | --- |
| [main.py](app/main.py) | FastAPI routes, accounts, authentication and scan access |
| [ingestion_module.py](app/ingestion_module.py) | File validation, metadata and image hashing |
| [detection_module.py](app/detection_module.py) | Detector inference and score aggregation |
| [forensic_visualization.py](app/forensic_visualization.py) | Forensic maps |
| [model_attribution.py](app/model_attribution.py) | Model attribution |
| [test.html](app/test.html), [test.css](app/test.css), [script.js](app/script.js) | Browser interface served by FastAPI |
