
from rfopt.components import load_components, show_catalogue_summary

for filename in [
    "data/components.csv",
    "data/components_synthetic.csv",
]:
    print(f"\n--- {filename} ---")
    catalogue = load_components(filename)
    show_catalogue_summary(catalogue)
