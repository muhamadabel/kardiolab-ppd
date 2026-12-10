FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py train_model.py ./
COPY data ./data
COPY model ./model
COPY static ./static

ENV HOST=0.0.0.0
ENV PORT=7860
EXPOSE 7860

CMD ["python", "app.py"]
