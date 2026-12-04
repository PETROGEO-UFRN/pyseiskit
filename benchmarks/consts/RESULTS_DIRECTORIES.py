from pathlib import Path

# writable folders for what a benchmark produces (mounted read-write in the benchmark service)
RESULTS_DIRECTORY: Path = Path(__file__).resolve().parent.parent.parent / "results"
# one JSON Lines file per benchmark part: raw records, for later analysis
REPORTS_DIRECTORY: Path = RESULTS_DIRECTORY / "reports"
# seismic outputs (.su, and later f-k spectra or .dat files)
OUTPUTS_DIRECTORY: Path = RESULTS_DIRECTORY / "outputs"
