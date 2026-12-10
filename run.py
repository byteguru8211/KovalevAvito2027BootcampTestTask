import argparse

from ranking.pipeline import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-features", action="store_true")
    parser.add_argument("--rounds", type=int, default=None, help="fix boosting rounds and skip validation")
    args = parser.parse_args()
    run(refresh_features=args.refresh_features, fixed_rounds=args.rounds)
