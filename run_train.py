from umud_vit.config import load_config
from umud_vit.train import run_training


def main() -> None:
    config = load_config()
    run_training(config)


if __name__ == "__main__":
    main()
