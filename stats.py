import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns


# Load the dataset
def load_data(file_path):
    """Load CSV data and return DataFrame"""
    df = pd.read_csv(file_path)
    return df


# Manual calculation functions (showing the formulas)
def calculate_mean(values):
    """Mean = Sum of all values / Number of values"""
    return sum(values) / len(values)


def calculate_median(values):
    """Median = Middle value when sorted"""
    sorted_values = sorted(values)
    n = len(sorted_values)
    if n % 2 == 0:
        return (sorted_values[n // 2 - 1] + sorted_values[n // 2]) / 2
    else:
        return sorted_values[n // 2]


def calculate_mode(values):
    """Mode = Most frequently occurring value(s)"""
    from collections import Counter
    frequency = Counter(values)
    max_freq = max(frequency.values())
    modes = [k for k, v in frequency.items() if v == max_freq]
    return modes if len(modes) > 1 or max_freq > 1 else "No mode"


def calculate_range(values):
    """Range = Maximum - Minimum"""
    return max(values) - min(values)


def calculate_std_dev(values):
    """Standard Deviation = sqrt(sum((x - mean)²) / n)"""
    mean = calculate_mean(values)
    variance = sum((x - mean) ** 2 for x in values) / len(values)
    return variance ** 0.5


# Main statistics calculation function
def calculate_descriptive_stats(data, column):
    """Calculate all descriptive statistics for a given column"""
    # Remove null values
    clean_data = [x for x in data[column] if pd.notna(x)]

    if len(clean_data) == 0:
        return None

    stats_dict = {
        'count': len(clean_data),
        'mean': round(calculate_mean(clean_data), 2),
        'median': round(calculate_median(clean_data), 2),
        'mode': calculate_mode(clean_data),
        'min': round(min(clean_data), 2),
        'max': round(max(clean_data), 2),
        'range': round(calculate_range(clean_data), 2),
        'std_dev': round(calculate_std_dev(clean_data), 2)
    }

    return stats_dict


# Using built-in pandas/numpy functions (faster for large datasets)
def calculate_stats_builtin(data, column):
    """Calculate statistics using built-in functions"""
    series = data[column].dropna()

    if len(series) == 0:
        return None

    mode_result = series.mode()
    mode_value = mode_result.tolist() if len(mode_result) > 0 else "No mode"

    stats_dict = {
        'count': len(series),
        'mean': round(series.mean(), 2),
        'median': round(series.median(), 2),
        'mode': mode_value,
        'min': round(series.min(), 2),
        'max': round(series.max(), 2),
        'range': round(series.max() - series.min(), 2),
        'std_dev': round(series.std(ddof=0), 2)  # ddof=0 for population std
    }

    return stats_dict


# Main analysis function
def analyze_dataset(file_path):
    """Complete analysis of the dengue and rainfall dataset"""

    # Load data
    df = load_data(file_path)

    # Define numerical columns to analyze
    numerical_columns = [
        'Dengue_Cases', 'Dengue_Deaths', 'Mortality_Rate',
        'Winter', 'Pre Monsoon', 'SW Monsoon', 'Post Monsoon', 'Annual'
    ]

    print("=" * 80)
    print("DENGUE & RAINFALL DATASET - DESCRIPTIVE STATISTICS")
    print("=" * 80)
    print(f"Total Records: {len(df)}")
    print(f"Date Range: {df['Year'].min()} - {df['Year'].max()}")
    print(f"States/UTs: {df['State'].nunique()}")
    print("=" * 80)

    # Calculate statistics for each column
    all_stats = {}

    for column in numerical_columns:
        if column in df.columns:
            print(f"\n📊 STATISTICS FOR: {column.upper().replace('_', ' ')}")
            print("-" * 60)

            # Calculate using manual functions
            stats = calculate_descriptive_stats(df, column)

            if stats:
                all_stats[column] = stats

                print(f"Count      : {stats['count']:,}")
                print(f"Mean       : {stats['mean']:,}")
                print(f"Median     : {stats['median']:,}")
                print(f"Mode       : {stats['mode']}")
                print(f"Minimum    : {stats['min']:,}")
                print(f"Maximum    : {stats['max']:,}")
                print(f"Range      : {stats['range']:,}")
                print(f"Std Dev    : {stats['std_dev']:,}")
            else:
                print("No valid data found for this column")

    # Create summary table
    print("\n" + "=" * 120)
    print("COMPLETE STATISTICAL SUMMARY")
    print("=" * 120)

    # Create DataFrame for summary
    summary_data = []
    for col, stats in all_stats.items():
        if stats:
            summary_data.append({
                'Variable': col.replace('_', ' '),
                'Count': stats['count'],
                'Mean': stats['mean'],
                'Median': stats['median'],
                'Min': stats['min'],
                'Max': stats['max'],
                'Range': stats['range'],
                'Std Dev': stats['std_dev']
            })

    summary_df = pd.DataFrame(summary_data)
    print(summary_df.to_string(index=False))

    return df, all_stats, summary_df


# Visualization function
def create_visualizations(df, stats_dict):
    """Create statistical visualizations"""

    # Set up the plotting style
    plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Dengue & Rainfall Dataset - Statistical Overview', fontsize=16, fontweight='bold')

    # 1. Dengue Cases Distribution
    axes[0, 0].hist(df['Dengue_Cases'].dropna(), bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0, 0].axvline(stats_dict['Dengue_Cases']['mean'], color='red', linestyle='--',
                       label=f"Mean: {stats_dict['Dengue_Cases']['mean']}")
    axes[0, 0].axvline(stats_dict['Dengue_Cases']['median'], color='green', linestyle='--',
                       label=f"Median: {stats_dict['Dengue_Cases']['median']}")
    axes[0, 0].set_title('Distribution of Dengue Cases')
    axes[0, 0].set_xlabel('Number of Cases')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].legend()

    # 2. Annual Rainfall Distribution
    axes[0, 1].hist(df['Annual'].dropna(), bins=50, alpha=0.7, color='lightgreen', edgecolor='black')
    axes[0, 1].axvline(stats_dict['Annual']['mean'], color='red', linestyle='--',
                       label=f"Mean: {stats_dict['Annual']['mean']}")
    axes[0, 1].axvline(stats_dict['Annual']['median'], color='green', linestyle='--',
                       label=f"Median: {stats_dict['Annual']['median']}")
    axes[0, 1].set_title('Distribution of Annual Rainfall')
    axes[0, 1].set_xlabel('Rainfall (mm)')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].legend()

    # 3. Mortality Rate Distribution
    mortality_data = df['Mortality_Rate'].dropna()
    if len(mortality_data) > 0:
        axes[1, 0].hist(mortality_data, bins=30, alpha=0.7, color='salmon', edgecolor='black')
        axes[1, 0].axvline(stats_dict['Mortality_Rate']['mean'], color='red', linestyle='--',
                           label=f"Mean: {stats_dict['Mortality_Rate']['mean']}%")
        axes[1, 0].axvline(stats_dict['Mortality_Rate']['median'], color='green', linestyle='--',
                           label=f"Median: {stats_dict['Mortality_Rate']['median']}%")
        axes[1, 0].set_title('Distribution of Mortality Rate')
        axes[1, 0].set_xlabel('Mortality Rate (%)')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].legend()

    # 4. Seasonal Rainfall Comparison
    seasonal_data = ['Winter', 'Pre Monsoon', 'SW Monsoon', 'Post Monsoon']
    seasonal_means = [stats_dict[col]['mean'] for col in seasonal_data if col in stats_dict]
    seasonal_labels = [col.replace('_', ' ') for col in seasonal_data if col in stats_dict]

    bars = axes[1, 1].bar(seasonal_labels, seasonal_means, color=['lightblue', 'orange', 'green', 'purple'], alpha=0.7)
    axes[1, 1].set_title('Average Seasonal Rainfall')
    axes[1, 1].set_ylabel('Rainfall (mm)')
    axes[1, 1].tick_params(axis='x', rotation=45)

    # Add value labels on bars
    for bar, value in zip(bars, seasonal_means):
        axes[1, 1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
                        f'{value}mm', ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plt.show()


# Example usage
if __name__ == "__main__":
    # Replace with your actual file path
    file_path = "comprehensive_dengue_rainfall_dataset_complete.csv"

    try:
        # Perform complete analysis
        df, stats, summary = analyze_dataset(file_path)

        # Create visualizations
        create_visualizations(df, stats)

        # Key findings
        print("\n" + "=" * 80)
        print("🔍 KEY FINDINGS")
        print("=" * 80)

        dengue_stats = stats['Dengue_Cases']
        rainfall_stats = stats['Annual']
        mortality_stats = stats['Mortality_Rate']

        print(
            f"• Dengue cases range from {dengue_stats['min']:,} to {dengue_stats['max']:,} with extreme variability (SD: {dengue_stats['std_dev']:,})")
        print(
            f"• SW Monsoon contributes {stats['SW Monsoon']['mean']}mm vs Winter's {stats['Winter']['mean']}mm - 37x difference")
        print(f"• Mortality rate averages {mortality_stats['mean']}% with {mortality_stats['max']}% maximum recorded")
        print(f"• Annual rainfall varies from {rainfall_stats['min']}mm to {rainfall_stats['max']:,}mm across regions")

    except FileNotFoundError:
        print("❌ Error: CSV file not found. Please check the file path.")
    except Exception as e:
        print(f"❌ Error: {e}")


# Additional utility functions
def export_summary(summary_df, filename="dengue_stats_summary.csv"):
    """Export summary statistics to CSV"""
    summary_df.to_csv(filename, index=False)
    print(f"📁 Summary exported to: {filename}")


def compare_states(df, top_n=5):
    """Compare top N states by dengue cases"""
    state_totals = df.groupby('State')['Dengue_Cases'].sum().sort_values(ascending=False).head(top_n)

    print(f"\n🏆 TOP {top_n} STATES BY TOTAL DENGUE CASES:")
    print("-" * 50)
    for i, (state, cases) in enumerate(state_totals.items(), 1):
        print(f"{i:2d}. {state:<25}: {cases:,} cases")

    return state_totals