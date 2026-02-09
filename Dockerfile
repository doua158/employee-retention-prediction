FROM python:3.9-slim

WORKDIR /app

# Installer dépendances système si nécessaire
RUN apt-get update && apt-get install -y gcc g++ && rm -rf /var/lib/apt/lists/*

# Installer Python packages
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copier tout le projet (app, modèles, fichiers, templates)
COPY . .

# Exposer le port Flask
EXPOSE 5000

# Lancer Flask
CMD ["python", "app_flask.py"]
