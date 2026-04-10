from umud_vit.config import load_config
from umud_vit.eda import run_eda


def main() -> None:
    config = load_config()
    run_eda(config)


if __name__ == "__main__":
    main()
