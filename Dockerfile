# Image légère : dépendances runtime de l'API seulement (section [project] du pyproject,
# sans les groupes eval/dev), installées avec uv depuis le lockfile : versions identiques
# à celles testées en CI. torch est tiré depuis l'index CPU de PyTorch (voir pyproject).
# L'index vectoriel (data/) est monté en volume, pas embarqué dans l'image : il est
# construit une fois en local (ingestion + chunking + embed) et réutilisé tel quel.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-default-groups --no-install-project

COPY src/ ./src/

EXPOSE 8000

# Les modèles d'embedding et de reranking sont téléchargés au premier appel (cache
# Hugging Face dans le conteneur) : premier /ask plus lent, les suivants rapides.
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
