"""
Exploratory Data Analysis (EDA) for Flight Price Prediction.

Reads the sampled flight dataset (5,000 rows) and generates visualizations:
1. Price Distribution - Histogram with KDE
2. Price by Airline - Box plot showing price spread per airline
3. Price vs. Days Left - Scatter plot showing relationship

Author: Autonomous MLOps Agent
Saved figures to: reports/figures/
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Configure seaborn style
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)
plt.rcParams["font.size"] = 10

# Paths
DATA_PATH = "data/raw/flights_sample.csv"
FIGURES_DIR = "reports/figures"

# Ensure figures directory exists
os.makedirs(FIGURES_DIR, exist_ok=True)


def load_data():
    """Load the sampled flight dataset."""
    print(f"Loading data from {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nData types:\n{df.dtypes}")
    print(f"\nMissing values:\n{df.isnull().sum()}")
    print(f"\nPrice statistics:\n{df['price'].describe()}")
    return df


def plot_price_distribution(df):
    """Plot price distribution histogram with KDE."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Histogram
    axes[0].hist(df["price"], bins=50, color="#6C5B7B", edgecolor="white", alpha=0.7)
    axes[0].set_title("Flight Price Distribution", fontsize=14)
    axes[0].set_xlabel("Price (₹)")
    axes[0].set_ylabel("Frequency")
    axes[0].axvline(df["price"].mean(), color="#C06C84", linestyle="--", label=f"Mean: ₹{df['price'].mean():,.0f}")
    axes[0].legend()

    # KDE
    sns.kdeplot(data=df, x="price", ax=axes[1], color="#6C5B7B", fill=True)
    axes[1].set_title("Price Density (KDE)", fontsize=14)
    axes[1].set_xlabel("Price (₹)")
    axes[1].set_ylabel("Density")

    plt.tight_layout()
    save_path = os.path.join(FIGURES_DIR, "price_distribution.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_price_by_airline(df):
    """Plot price distribution by airline as box plot."""
    # Sort by median price for better visualization
    median_prices = df.groupby("airline")["price"].median().sort_values()
    sorted_airlines = median_prices.index.tolist()

    fig, ax = plt.subplots(figsize=(14, 6))
    box_data = [df[df["airline"] == a]["price"].dropna().values for a in sorted_airlines]

    bp = ax.boxplot(
        box_data,
        tick_labels=sorted_airlines,
        patch_artist=True,
        showfliers=False,  # Hide outliers for cleaner plot
    )

    # Color boxes
    colors = ["#6C5B7B", "#C06C84", "#F8F9FA", "#52796F", "#84A59D", "#A38685"]
    for patch, color in zip(bp["boxes"], colors * len(bp["boxes"])):
        patch.set_facecolor(color)

    ax.set_title("Flight Price by Airline (Box Plot)", fontsize=14)
    ax.set_xlabel("Airline")
    ax.set_ylabel("Price (₹)")
    ax.tick_params(axis="x", rotation=45)

    plt.tight_layout()
    save_path = os.path.join(FIGURES_DIR, "price_by_airline.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_price_vs_days_left(df):
    """Plot scatter plot of price vs. days left."""
    fig, ax = plt.subplots(figsize=(14, 6))

    # Use alpha transparency for overlapping points
    scatter = ax.scatter(
        df["days_left"],
        df["price"],
        c=df["price"],
        cmap="viridis",
        alpha=0.4,
        s=15,
        edgecolors="none",
    )

    ax.set_title("Flight Price vs. Days Until Departure", fontsize=14)
    ax.set_xlabel("Days Left (Booking to Departure)")
    ax.set_ylabel("Price (₹)")
    ax.set_xscale("log", base=10)  # Log scale for better visibility
    plt.colorbar(scatter, ax=ax, label="Price (₹)")

    plt.tight_layout()
    save_path = os.path.join(FIGURES_DIR, "price_vs_days_left.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def main():
    """Run all EDA visualizations."""
    print("=" * 60)
    print("  Flight Price Prediction - EDA")
    print("=" * 60)

    # Load data
    df = load_data()

    # Generate visualizations
    print("\n[1/3] Plotting price distribution...")
    plot_price_distribution(df)

    print("\n[2/3] Plotting price by airline...")
    plot_price_by_airline(df)

    print("\n[3/3] Plotting price vs. days left...")
    plot_price_vs_days_left(df)

    print("\n" + "=" * 60)
    print("  EDA Complete! All figures saved to: reports/figures/")
    print("=" * 60)


if __name__ == "__main__":
    main()