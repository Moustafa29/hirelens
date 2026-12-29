# Hugging Face Space image. The Space holds only this file and README.md; the code comes from GitHub.
# To deploy a new version: push to GitHub, then Settings > "Factory rebuild" in the Space.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

# Spaces run the container as user 1000
RUN useradd --create-home --uid 1000 hirelens
WORKDIR /app

ARG REPO=https://github.com/Moustafa29/hirelens.git
ARG BRANCH=main
RUN git clone --depth 1 --branch "$BRANCH" "$REPO" /tmp/src \
    && cp -r /tmp/src/app /tmp/src/requirements.txt /app/ \
    && rm -rf /tmp/src \
    && pip install -r requirements.txt

USER hirelens
EXPOSE 7860
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
