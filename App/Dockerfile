FROM python:3.10

WORKDIR /app

# Only copy the requirements first to enable caching, cuts from mins to secs
COPY requirements.txt .

# Install dependencies early so they get cached
RUN pip install --upgrade pip \
    && pip install -r requirements.txt \
    && playwright install --with-deps

# Now copy the rest of the source code
COPY . .

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
