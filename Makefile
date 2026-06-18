.PHONY: data app test clean

data:
	python data/download_data.py

app:
	streamlit run app/streamlit_app.py

test:
	python -m pytest tests -q

clean:
	python -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('*') if p.is_dir() and p.name in {'__pycache__', '.pytest_cache', '.ipynb_checkpoints'}]"
