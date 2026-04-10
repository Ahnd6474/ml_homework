from umud_vit.config import load_config
from umud_vit.predict import run_prediction


def main() -> None:
    config = load_config()
    run_prediction(config)


if __name__ == "__main__":
    main()
