IMAGE_NAME = doua_omrani_mlops
CONTAINER_NAME = test_container

.PHONY: all install prepare train evaluate save ci docker-build docker-run docker-logs docker-stop

# Targets existants
all: install prepare train save evaluate

install:
	pip install -r requirements.txt

prepare:
	python main.py --prepare

train:
	python main.py --train

evaluate:
	python main.py --evaluate

save:
	python main.py --save

ci-format:
	black .

ci-lint:
	pylint *.py || true

ci-security:
	bandit -r model_pipeline.py main.py -q

ci: ci-format ci-lint ci-security

api:
	uvicorn app:app --reload --host 0.0.0.0 --port 8000

api-docs:
	@echo "Ouvre ton navigateur : http://127.0.0.1:8000/docs"

web:
	python app_flask.py

mlflow:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5001

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000

# ------------------------
# Docker targets
# ------------------------
docker-build:
	docker build -t $(IMAGE_NAME) .

docker-run:
	-docker rm -f $(CONTAINER_NAME) || true
	docker run -d -p 8000:80 --name $(CONTAINER_NAME) $(IMAGE_NAME)

docker-logs:
	docker logs -f $(CONTAINER_NAME)

docker-stop:
	docker stop $(CONTAINER_NAME)
	docker rm $(CONTAINER_NAME)


build:
	docker build -t doua_omrani_ds_mlops .

run:
	docker run -d -p 5000:5000 --name doua_omrani_ds_mlops doua_omrani_ds_mlops

push:
	docker tag doua_omrani_ds_mlops doua123/doua_omrani_ds_mlops:latest
	docker push doua123/doua_omrani_ds_mlops:latest

