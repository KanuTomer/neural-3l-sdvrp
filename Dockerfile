# The demo app and the API on one server, on the processor alone (no GPU needed).
#   docker build -t neural-3l-sdvrp .
#   docker run --rm -p 7860:7860 neural-3l-sdvrp      then open http://localhost:7860
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    NUMBA_CACHE_DIR=/srv/numba-cache GRADIO_ANALYTICS_ENABLED=False

# PyTorch without the GPU parts first: the same version as in requirements.txt, much smaller.
RUN pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt /srv/app/
RUN pip install -r /srv/app/requirements.txt

RUN useradd --create-home --uid 1000 demo
WORKDIR /srv/app
COPY --chown=demo . .
RUN mkdir -p "$NUMBA_CACHE_DIR" && chown demo "$NUMBA_CACHE_DIR"
USER demo

# Compile the packer once now, so that the first visitor doesn't wait for it.
RUN python -c "from routing3l.solve import warm_up; warm_up()"

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/api/health', timeout=4)"
CMD ["python", "-m", "app.api", "--host", "0.0.0.0", "--port", "7860"]
