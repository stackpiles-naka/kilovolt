"""Experiment 004: three-stage restore and skeleton/allocator profiles."""
from benchmarks import pipeline

VARIANTS = ("baseline", "v3", "stage1", "stage2", "stage4")
DESCRIPTIONS = {
    "baseline": "conventional Transformers loader",
    "v3": "Experiment 003 combined reference, with skeleton profiling",
    "stage1": "independent reader, one SHA-256 worker, DMA, overlapped skeleton",
    "stage2": "independent reader, two SHA-256 workers, DMA, overlapped skeleton",
    "stage4": "independent reader, four SHA-256 workers, DMA, overlapped skeleton",
}


def main(argv=None):
    return pipeline.main(argv, experiment_id="004", variant_defaults=VARIANTS,
                         descriptions=DESCRIPTIONS, references=("baseline","v3"))


if __name__ == "__main__":
    raise SystemExit(main())
