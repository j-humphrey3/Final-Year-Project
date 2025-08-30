# Machine Learning for Tech Support Scam Classification API


This project provides a FastAPI web service that classifies websites as either legitimate or tech support scams using both screenshot and HTML content analysis.

## Project Structure

- `app.py` — Main FastAPI app combining both classifiers
- `img-classifier.keras` — Trained image classifier model (EfficientNetB0)
- `html-classifier/` — Directory containing the DistilBERT HTML classifier files
- `requirements.txt` — Python dependencies
- `Dockerfile` — For containerised deployment

## Installation

Make sure you have Python 3.9+ and [Playwright dependencies installed](https://playwright.dev/python/docs/intro#installation).

```bash
pip install -r requirements.txt
playwright install
```

## Running the API

```bash
uvicorn app:app --reload
```

The API will be available at `http://localhost:8000/classify`.

## Input Format

Send a POST request with:

```json
{
  "url": "https://example.com"
}
```

The API will return predicted scores from the image and HTML classifiers along with a combined score.

## Docker (Optional)

To build and run in Docker:

```bash
docker build -t api-classifier-app .
docker run -p 8000:8000 api-classifier-app
```

## Notes

- Image classifier: Keras EfficientNetB0
- HTML classifier: Hugging Face DistilBERT
- Both trained using data from PopupDB.org and manually captured legitimate websites
- The Dataset used for training can be downloaded [here](https://uniofleicester-my.sharepoint.com/:u:/g/personal/jh884_student_le_ac_uk/EWjAwgKReLxAp2vdfET5CREB8TGcN2Iz1LBelcXXVVPc4g?e=8dIVwm).
