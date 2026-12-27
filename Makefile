BLOOD ?= $(if $(wildcard $(HOME)/.blood/bin/blood),$(HOME)/.blood/bin/blood,blood)
.PHONY: build gpu test demo serve serve-live benchmark check reproduce plots reproduce-plots

build: pore-kernel
pore-kernel: $(wildcard kernel/*.blood)
	cd kernel && $(BLOOD) build --release -o ../pore-kernel

gpu:
	$(MAKE) -C metal

test: build
	cd kernel && $(BLOOD) test
	uv run pytest -q

check: test
	cd kernel && $(BLOOD) check && $(BLOOD) lint
	uv run ruff check *.py metal/tests/*.py

data/font.raw: samples.py
	uv run python samples.py font

data/Fontainebleau.raw data/random.raw: data/font.raw
	@test -f $@ || uv run python samples.py font

demo: build data/Fontainebleau.raw data/random.raw
	uv run python porepath.py data/Fontainebleau.raw 96 96 96 --method blood-native --depth 24 --workers 4 --out out/demo
	uv run python porepath.py data/random.raw 96 96 96 --method adaptive --depth 24 --workers 4 --out out/demo_frag
	@if [ -f data/Berea96.raw ]; then \
		uv run python porepath.py data/Berea96.raw 96 96 96 --method blood-native --depth 24 --workers 4 --out out/demo_berea; \
		uv run python make_view.py out/demo out/site --preset "Berea 96³=out/demo_berea" --preset "Fragmented 96³=out/demo_frag"; \
	else \
		uv run python make_view.py out/demo out/site --preset "Fragmented 96³=out/demo_frag"; \
	fi

out/site/index.html:
	$(MAKE) demo

serve: out/site/index.html
	uv run python -m http.server 8449 --bind 127.0.0.1 --directory out/site

serve-live: out/site/index.html
	uv run python serve_live.py --site out/site --port 8449

benchmark: build data/font.raw
	uv run python bench.py data/font.raw 300 288 288 --methods blood-native adaptive recompute selective compressed reference --workers 1 2 4 --repeat 5 --depth 32 --csv out/font.csv

plots:
	uv run --with matplotlib python plot_results.py --results-dir results

reproduce-plots:
	uv run --with matplotlib python plot_results.py --results-dir out --out-dir out/figures

reproduce: build gpu
	uv run python samples.py font
	uv run python samples.py berea
	uv run python bench.py data/font.raw 300 288 288 --methods blood-native adaptive recompute selective compressed reference metal hybrid all-runs packed-all --workers 1 2 4 --csv out/font.csv
	uv run python bench.py data/font.raw 300 288 288 --methods blood-native selective --workers 1 2 4 6 8 --csv out/font_cores.csv
	for d in 8 16 32 64 128; do uv run python bench.py data/Berea128.raw 128 724 724 --methods blood-native selective --workers 4 --depth $$d --csv out/berea_depth$$d.csv || exit 1; done
	uv run python bench.py data/Berea128.raw 128 724 724 --methods blood-native adaptive recompute selective compressed reference packed-all metal hybrid --workers 1 4 --csv out/berea.csv
	uv run python bench.py data/random.raw 96 96 96 --methods blood-native adaptive recompute selective compressed reference packed-all metal hybrid --workers 1 4 --csv out/fragmented.csv
	for n in 1 2 4; do uv run python bench.py data/weak$$n.raw $$((32*n)) 724 724 --methods blood-native selective --workers $$n --csv out/weak$$n.csv || exit 1; done
