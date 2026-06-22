import argparse

from eval import evaluate
from train import train


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ESC-Net open-vocabulary segmentation")
    parser.add_argument("--mode", required=True, choices=("train", "eval"))
    parser.add_argument("--config", required=True)
    arguments = parser.parse_args()
    train(arguments.config) if arguments.mode == "train" else evaluate(arguments.config)
