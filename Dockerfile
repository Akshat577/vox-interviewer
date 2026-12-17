FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md ./
COPY src ./src

RUN uv pip install --system --no-cache .

EXPOSE 8010

CMD ["uvicorn", "vox_interviewer.api.app:app", "--host", "0.0.0.0", "--port", "8010"]
