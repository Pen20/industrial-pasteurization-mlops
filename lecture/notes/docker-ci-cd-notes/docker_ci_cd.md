# Docker, Docker Compose and CI/CD

*440MI — Data-Driven Systems Engineering | Model Deployment and MLOps Good Practices*

## 1. Differences between Docker, Dockerfile, Docker Compose, CI and CD

| Concept | Nature | Purpose |
|---|---|---|
| Docker | Containerization technology | Build images and run containers. |
| Dockerfile | Build instructions | Define how to construct an image. |
| Docker image | Software artifact | Package application code, dependencies and runtime. |
| Docker container | Instance of an image | Execute an application in an isolated environment. |
| Docker Compose | Multi-container management tool | Define and run interconnected services. |
| `compose.yaml` | Configuration file | Describe services, networks, volumes and runtime settings. |
| Continuous Integration (CI) | Engineering practice | Frequently integrate and automatically validate code changes. |
| Continuous Delivery (CD) | Engineering practice | Keep validated software ready for release. |
| Continuous Deployment (CD) | Engineering practice | Automatically deploy validated changes to the target environment. |

## 2. Docker and Dockerfile

Docker is the technology; a Dockerfile is the recipe used to build an image. An image is a packaged template, while a container is an instance of that image.

![From source code and Dockerfile to image and container](images/docker-build.png)

Create `app.py`:

```python
print("Hello from a Docker container!")
```

Create `Dockerfile` in the same directory:

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY app.py .
CMD ["python", "app.py"]
```

| Instruction | Meaning |
|---|---|
| `FROM` | Select the official Python base image. |
| `WORKDIR` | Set the working directory inside the image. |
| `COPY` | Copy the application into the image. |
| `CMD` | Specify the default runtime command. |

Build and run:

```bash
docker build -t lecture-hello:1.0 .
docker image ls lecture-hello
docker run --rm lecture-hello:1.0
```

Expected output: `Hello from a Docker container!`.

The name `lecture-hello:1.0` is chosen by the developer, not provided by Python. The `.` specifies the build context. The `--rm` option removes the container after it exits, not the image.

Demonstrate failure and success:

```bash
docker run --rm lecture-hello:1.0 python missing.py
echo $?
docker run --rm lecture-hello:1.0
echo $?
```

The first command overrides `CMD` and attempts to execute a nonexistent file (expected exit code 2). The second uses the default command (expected exit code 0). Automated pipelines use exit codes to detect failures.

### Docker Compose in the industrial project

A Dockerfile defines how to build an image; Compose defines how services run together. Compose can also build images from Dockerfiles.

![Simplified pasteurization service architecture](images/compose.png)

In the industrial pasteurization project, MLflow manages experiments and registered models, FastAPI serves predictions, and Streamlit displays monitoring information. From the project directory, with its required artifacts and configuration available:

```bash
docker compose up -d
docker compose ps
docker compose down
```

## 4. Where do CI and CD fit in?

Docker and Docker Compose do not constitute CI/CD by themselves. CI/CD automates validation and release activities.

### Continuous Integration

Consider `calculator.py`:

```python
def add(a, b):
    return a + b
```

And `test_calculator.py`:

```python
import unittest
from calculator import add

class CalculatorTests(unittest.TestCase):
    def test_positive(self):
        self.assertEqual(add(2, 3), 5)

    def test_negative(self):
        self.assertEqual(add(-2, 3), 1)

    def test_zero(self):
        self.assertEqual(add(0, 0), 0)
```

Run the tests from the directory containing both files:

```bash
python -m unittest -v
echo $?
```

Expected: three tests pass and exit code 0. Introduce a defect:

```bash
sed -i 's/return a + b/return a - b/' calculator.py
python -B -m unittest -v
echo $?
```

Expected: two tests fail, one passes, and exit code 1. Restore the correct implementation:

```bash
sed -i 's/return a - b/return a + b/' calculator.py
python -B -m unittest -v
echo $?
```

Expected: all three tests pass again. These commands use GNU sed (Linux/WSL).

A minimal GitHub Actions workflow, stored at `.github/workflows/ci.yml` at the repository root, automates the tests:

```yaml
name: Simple CI
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.12'
      - run: python -m unittest -v
```

Push the correct implementation, the intentional defect, and the correction as three separate commits to a dedicated demonstration repository. Inspect each run under the Actions tab. Do not introduce intentional defects into a production repository.

![Quality gate: passing tests allow delivery; failing tests block dependent jobs](images/quality-gate.png)

### Continuous Delivery and Continuous Deployment

Continuous delivery keeps validated software ready for release. A delivery pipeline can build and test a Docker image, tag it, and publish it to GitHub Container Registry (GHCR). Publication requires appropriate registry permissions. The minimal workflow above demonstrates CI only; image publication requires additional jobs.

Continuous deployment goes further by automatically releasing validated changes to the target environment without a manual release step.

## 5. How these technologies work together

![End-to-end integration of GitHub Actions, Docker, GHCR and AWS](images/end-to-end.png)

| Stage | Tool or artifact | Responsibility |
|---|---|---|
| Development | Git, source code and tests | Record and integrate changes. |
| Validation | GitHub Actions | Execute automated tests and validate builds. |
| Packaging | Docker and Dockerfile | Construct a runnable software image. |
| Delivery | GHCR | Store versioned, validated images. |
| Deployment | AWS EC2 | Provide the target execution environment. |
| Service management | Docker Compose and compose.yaml | Run and connect the application services. |

In our industrial pasteurization project, GitHub Actions automates software validation and image publication. The AWS deployment was performed manually using a locally built and transferred image, rather than automatically pulling the published GHCR image. Consequently, the project demonstrates CI, automated image delivery and manual cloud deployment, not continuous deployment. Model artifacts and data are managed separately from the software image.

**Key takeaway:** Docker packages and runs software; Docker Compose coordinates services; CI validates changes; continuous delivery prepares releases; continuous deployment automates their rollout.

---

Teaching note: the diagrams are static illustrations, and the example outputs are expected results, not a record of a new execution. The original section numbering is retained to match the lecture explanation.
