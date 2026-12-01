make install
	pip install --upgrade pip/
	pip install -r requirements.txt

make format
	black .

make test
	pytest -v --disable-warnings
	pytest * tests/test_*.py --disable-warnings

make lint
	flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics
	flake8 . --count --exit-zero --max-complexity=10 --max-line-length=127 --statistics

#make build

make all
	install, format, test, lint