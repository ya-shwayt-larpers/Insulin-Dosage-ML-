FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ISLET_ALLOW_REMOTE=1 \
    UV_COMPILE_BYTECODE=0 \
    UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/opt/uv_python

COPY requirements/ ./requirements/

RUN uv pip install --system --no-cache -r requirements/requirements_api.txt \
    && uv venv --python 3.12 /opt/venvs/sk161 \
    && uv pip install --no-cache --python /opt/venvs/sk161/bin/python -r requirements/requirements_sk161.txt \
    && uv venv --python 3.13 /opt/venvs/sk190 \
    && uv pip install --no-cache --python /opt/venvs/sk190/bin/python -r requirements/requirements_sk190.txt

ENV ISLET_SK161_PYTHON=/opt/venvs/sk161/bin/python \
    ISLET_SK190_PYTHON=/opt/venvs/sk190/bin/python \
    PORT=10000

COPY . .

EXPOSE 10000

CMD ["python", "-B", "app.py"]
