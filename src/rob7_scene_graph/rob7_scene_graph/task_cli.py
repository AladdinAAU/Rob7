"""Offline task probe. No ROS, network, model loading, or graph writes."""

import argparse
import json
from pathlib import Path

from .task_reasoning import TaskReasoner
from rob7_scene_graph_viewer.server import product_answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", required=True)
    parser.add_argument("--output", required=True, help="Separate task-state directory")
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--max-candidates", type=int, default=12)
    parser.add_argument("--max-images", type=int, default=4)
    parser.add_argument("--debug", action="store_true", help="Print full validation diagnostics")
    args = parser.parse_args()
    source, output = Path(args.graph).resolve(), Path(args.output).resolve()
    if output.is_relative_to(source.parent) or source.is_relative_to(output):
        parser.error(
            "use a separate task output directory outside the input graph directory"
        )
    state = json.loads(source.read_bytes())
    reasoner = TaskReasoner(
        output, max_candidates=args.max_candidates, max_images=args.max_images
    )
    try:
        reasoner.submit(state, args.instruction)
        # Re-read to detect updates while retrieving. Never overwrite the input.
        result = reasoner.finish(json.loads(source.read_bytes()))
        print(json.dumps(result if args.debug else product_answer(result), indent=2))
    finally:
        reasoner.close()


if __name__ == "__main__":
    main()
