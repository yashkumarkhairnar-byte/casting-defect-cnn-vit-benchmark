"""Top-level reproducibility entrypoint: re-runs statistical aggregation and rebuilds all paper tables and figures from predictions/ and results/."""
from pathlib import Path
import sys

REV_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REV_DIR))

from analysis.stats import analyze_all
from scripts.generate_figures_and_tables import generate_all


def main():
    analyze_all()
    generate_all(REV_DIR)
    print("Reproduced all statistical summaries, paper tables, and figures cleanly.")


if __name__ == "__main__":
    main()
