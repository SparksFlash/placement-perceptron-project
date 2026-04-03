# Placement Perceptron Project

This is a small student project for placement prediction.

## Project summary

- Input features:
  - `cgpa`
  - `resume_score`
- Output:
  - `Placed`
  - `Not Placed`
- Tech stack:
  - FastAPI
  - NumPy-based perceptron model
  - Docker

## Files

- [main.py](main.py) — FastAPI backend
- [placement.csv](placement.csv) — dataset
- [Dockerfile](Dockerfile) — Docker image config

## How to run locally with Docker

1. Build the image
	```bash
	docker build -t placement-perceptron-api .
	```

2. Start the container
	```bash
	docker run -d --name placement-api -p 8000:8000 placement-perceptron-api
	```

3. Open the API docs
	- `http://127.0.0.1:8000/docs`

4. Test the API
	```bash
	curl -X POST "http://127.0.0.1:8000/predict" \
	  -H "Content-Type: application/json" \
	  -d '{"cgpa": 7.4, "resume_score": 7.1}'
	```

## How another device can run this project

If the image is already pushed to Docker Hub, another device only needs Docker installed.

1. Log in to Docker Hub if the image is private
	```bash
	docker login
	```

2. Pull the image
	```bash
	docker pull sparksflash/placement-perceptron-api:latest
	```

3. Run the container
	```bash
	docker run -d --name placement-api -p 8000:8000 sparksflash/placement-perceptron-api:latest
	```

4. Open on that device
	- `http://localhost:8000/docs`

If the API is running on a remote machine, use that machine's IP instead of `localhost`.
