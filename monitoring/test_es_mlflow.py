import mlflow
import traceback

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("atelier7-monitoring")

try:
    with mlflow.start_run() as run:
        rid = run.info.run_id
        acc = 0.93
        mlflow.log_metric("accuracy", acc, step=1)

        # ... ton envoi Elasticsearch ici ...

        print("OK")
except Exception as e:
    mlflow.log_param("error", str(e))
    mlflow.log_text(traceback.format_exc(), "error_trace.txt")
    raise

