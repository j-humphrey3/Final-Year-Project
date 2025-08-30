import os
import io
import asyncio
import uvicorn
import requests
import numpy as np
from PIL import Image
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.models import load_model
from playwright.async_api import async_playwright
from trafilatura import extract

#configs
HTML_MODEL_PATH = "html-classifier"
IMG_MODEL_PATH = "img-classifier.keras"
IMG_SIZE = (224, 224)
PLAYWRIGHT_TIMEOUT = 15000  # 15 seconds timeout to allow more complete page loads

#init API, load models
app = FastAPI()
html_tokeniser = DistilBertTokenizerFast.from_pretrained(HTML_MODEL_PATH)
html_model = DistilBertForSequenceClassification.from_pretrained(HTML_MODEL_PATH)
img_model = load_model(IMG_MODEL_PATH)

playwright = None
browser = None

class URLRequest(BaseModel):
    url: str

#init playwright browser
@app.on_event("startup")
async def startup_event():
    global playwright, browser
    playwright = await async_playwright().start()
    browser = await playwright.chromium.launch()
    print("Started Playwright")

#clean up on shutdown 
@app.on_event("shutdown")
async def shutdown_event():
    await browser.close()
    await playwright.stop()

#utils
def preprocess_image(image: Image.Image) -> np.ndarray:
    image = image.resize(IMG_SIZE)
    array = np.asarray(image).astype(np.float32)
    array = preprocess_input(array)
    return np.expand_dims(array, axis=0)# shape (1, 224, 224, 3)


def preprocess_html(raw_html: str):
    text = extract(raw_html) or ""
    tokens = html_tokeniser(text, truncation=True, max_length=512, return_tensors="pt")
    return tokens

# AI helped structure async FastAPI endpoint logic and integration with Playwright + model inference
async def fetch_website_content(url: str):
    try:
        context = await browser.new_context(user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/114.0.0.0 Safari/537.36")
        page = await context.new_page()
        await page.set_viewport_size({"width": 1920, "height": 1080})
        await page.goto(url, wait_until="domcontentloaded", timeout=PLAYWRIGHT_TIMEOUT)
        screenshot_bytes = await page.screenshot(full_page=False)
        content = await page.content()

        await context.close()

        image = Image.open(io.BytesIO(screenshot_bytes))

        return content, image
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to fetch page: {str(e)}")

#prediction endpoint
@app.post("/classify")
async def classify_url(request: URLRequest):
    #fetch HTML and screenshot
    html, screenshot = await fetch_website_content(request.url)

    #run image classifier
    img_input = preprocess_image(screenshot)
    img_score = float(img_model.predict(img_input, verbose=0)[0][0])

    #run HTML classifier
    html_input = preprocess_html(html)
    html_output = html_model(**html_input)
    html_score = float(html_output.logits.softmax(dim=1)[0][1])

    #combine scores
    final_score = (img_score + html_score) / 2
    label = "scam" if final_score > 0.5 else "legit"

    #return json
    return {
        "url": request.url,
        "img_score": round(img_score, 4),
        "html_score": html_score, #super confident
        "final_score": round(final_score, 4),
        "label": label
    }

#go
if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)

