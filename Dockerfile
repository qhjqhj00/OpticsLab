FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY opticslab ./opticslab

RUN pip install --no-cache-dir .

EXPOSE 8765
VOLUME ["/runs"]

ENTRYPOINT ["opticslab-env"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8765", "--runs-dir", "/runs"]
