.PHONY: demo verify online tray

demo:
	python3 scripts/prepare_weights.py
	uv run --locked --extra demo python workcell/standalone.py

verify:
	uv run --locked python -m unittest discover -s tests
	uv run --locked python scripts/check_evidence.py
	uv run --locked python workcell/verify_parallel.py benchmarks/parallel/taught
	uv run --locked python workcell/verify_parallel.py benchmarks/parallel/shortcut

online:
	bash workcell/Run_CPU_Sorting.command --scene mixed_eight --carry-route shortcut

tray:
	bash workcell/Run_CPU_Sorting.command --scene moving_tray --carry-route shortcut
