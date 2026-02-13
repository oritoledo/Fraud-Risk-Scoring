train:
	python -m src.train

eval:
	python -m src.evaluate

threshold:
	python -m src.threshold

infer:
	python -m src.infer

api:
	uvicorn api.app:app --reload
