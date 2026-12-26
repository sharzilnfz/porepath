BLOOD ?= $(if $(wildcard $(HOME)/.blood/bin/blood),$(HOME)/.blood/bin/blood,blood)
.PHONY: build gpu test demo serve benchmark check

build: pore-kernel
pore-kernel: kernel/main.blood kernel/package.blood
	cd kernel && $(BLOOD) build --release -o ../pore-kernel

gpu:
	$(MAKE) -C metal

test: build
	cd kernel && $(BLOOD) test
	uv run pytest -q

check: test
	cd kernel && $(BLOOD) check && $(BLOOD) lint
	uv run ruff check *.py

data/font.raw data/Fontainebleau.raw: samples.py
	uv run python samples.py font

demo: build data/Fontainebleau.raw
	uv run python porepath.py data/Fontainebleau.raw 96 96 96 --depth 24 --workers 4 --out out/demo
	uv run python make_view.py out/demo out/site

serve: demo
	uv run python -m http.server 8449 --bind 127.0.0.1 --directory out/site

benchmark: build data/font.raw
	uv run python bench.py data/font.raw 300 288 288 --methods selective all-runs compressed reference --workers 1 2 4 --repeat 5 --depth 32 --csv out/font.csv

.PHONY: reproduce
reproduce: build gpu
	uv run python samples.py font
	uv run python samples.py berea
	uv run python bench.py data/font.raw 300 288 288 --methods selective compressed reference metal all-runs packed-all --csv out/font.csv
	uv run python bench.py data/Berea128.raw 128 724 724 --methods selective compressed reference packed-all metal --workers 1 4 --csv out/berea.csv
	uv run python bench.py data/random.raw 96 96 96 --methods selective compressed reference packed-all metal --workers 1 4 --csv out/fragmented.csv
	for n in 1 2 4; do uv run python bench.py data/weak$$n.raw $$((32*n)) 724 724 --methods selective --workers $$n --csv out/weak$$n.csv || exit 1; done
