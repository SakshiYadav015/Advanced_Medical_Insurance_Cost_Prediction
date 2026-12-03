from pathlib import Path

folders = [
    "data/raw",
    "data/processed",
    "notebooks",
    "models",
    "reports/figures",
    "src",
    "app",
]

for folder in folders:
    Path(folder).mkdir(parents=True, exist_ok=True)
    print(f"Created: {folder}")

print("\nProject folder structure created successfully!")
