# Lightweight image for the Streamlit demo UI (talks to the API over HTTP).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN useradd --system --create-home ui
WORKDIR /ui
RUN pip install "streamlit>=1.38" "pandas>=2.2,<3" "requests>=2.32"
COPY --chown=ui:ui streamlit_app.py .
USER ui
EXPOSE 8501
CMD ["streamlit", "run", "streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
