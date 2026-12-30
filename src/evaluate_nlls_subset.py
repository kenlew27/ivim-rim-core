"""Standalone serial NLLS entry point using the same protocol and cache as parallel runs."""
from evaluate_nlls_parallel import main as evaluate_nlls


def main():
    evaluate_nlls(default_workers=1)


if __name__ == "__main__":
    main()
