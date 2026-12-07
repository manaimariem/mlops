import subprocess
from pathlib import Path
from prefect import flow, task

PROJECT_DIR = str(Path(__file__).resolve().parent)
LOCAL_IMAGE = "mariem_manai_4ds_mlops"
REMOTE_IMAGE = "maryem2407/mariem_manai_4ds_mlops:latest"
CONTAINER_NAME = "fastapi-mlflow-cd"
HOST_PORT = 8000
CONTAINER_PORT = 8000


@task(name="Build Image", retries=1, retry_delay_seconds=5)
def build_image_task(image_name: str = LOCAL_IMAGE, context_dir: str = PROJECT_DIR) -> str:
    subprocess.run(
        ["docker", "build", "-t", image_name, context_dir],
        check=True,
    )
    return image_name


@task(name="Tag and Push Image", retries=2, retry_delay_seconds=10)
def push_image_task(local_image: str = LOCAL_IMAGE, remote_image: str = REMOTE_IMAGE) -> str:
    subprocess.run(["docker", "tag", local_image, remote_image], check=True)
    subprocess.run(["docker", "push", remote_image], check=True)
    return remote_image


@task(name="Run Container")
def run_container_task(
    image_name: str = REMOTE_IMAGE,
    container_name: str = CONTAINER_NAME,
    host_port: int = HOST_PORT,
    container_port: int = CONTAINER_PORT,
) -> str:
    # Arrête et supprime l'ancien conteneur s'il existe déjà pour éviter un conflit de nom ou de port
    subprocess.run(["docker", "rm", "-f", container_name], check=False)
    subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            container_name,
            "-p",
            f"{host_port}:{container_port}",
            image_name,
        ],
        check=True,
    )
    return container_name


@flow(name="docker")
def docker_flow() -> None:
    built = build_image_task()
    pushed = push_image_task(local_image=built)
    run_container_task(image_name=pushed)


@flow(name="cd-pipeline")
def cd_flow() -> None:
    docker_flow()


if __name__ == "__main__":
    docker_flow()
