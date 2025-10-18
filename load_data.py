from datasets import load_dataset

# Load IMDb dataset
dataset = load_dataset("imdb")

# Show structure
print(dataset)

# Display sample reviews
print("\n🔍 Sample training data:")
print(dataset["train"][0])
print(dataset["train"][1])

# Count labels
label_counts = dataset["train"].features["label"].names
print("\n📊 Labels:", label_counts)