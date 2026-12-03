# Use an official Python runtime as a parent image
FROM python:3.12-slim-bookworm

# The installer requires curl (and certificates) to download the release archive
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates

# Download and run the uv installer
ADD https://astral.sh/uv/install.sh /uv-installer.sh
RUN sh /uv-installer.sh && rm /uv-installer.sh
ENV PATH="/root/.local/bin/:$PATH"

WORKDIR /code

# Install dependencies
COPY pyproject.toml uv.lock* /code/
RUN uv sync

# Copy the application code and the prepared avatars / garments (zipped: data/avatars, data/garments)
COPY ./app /code/app
COPY ./data/assets.zip /code/data/assets.zip
RUN python -m zipfile -e /code/data/assets.zip /code

CMD ["uv", "run", "fastapi", "run", "app/main.py", "--port", "80"]
