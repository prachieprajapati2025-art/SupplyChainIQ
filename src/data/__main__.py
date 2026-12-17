"""CLI entrypoint for seeding SupplyChainIQ database (`python -m src.data`)."""

from src.data.seeder import seed_default_database


def main() -> None:
    summary, stats = seed_default_database()
    print("Seed Summary:", summary.to_dict())
    print("Dataset Statistics:", stats)


if __name__ == "__main__":
    main()
