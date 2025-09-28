import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
import warnings

warnings.filterwarnings('ignore')

# Set style for beautiful plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Read the CSV file
try:
    df = pd.read_csv('comprehensive_dengue_rainfall_dataset_complete.csv')
    print(f"Dataset loaded successfully with {len(df)} rows and {len(df.columns)} columns")
except:
    print("Please ensure the CSV file is in the same directory as this script")
    exit()

# Define beautiful color palettes
colors_modern = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD', '#98D8C8', '#FFD93D', '#6BCF7F']
colors_gradient = ['#667eea', '#764ba2', '#f093fb', '#f5576c', '#4facfe', '#00f2fe']

# ================================
# CHART 1: LINE CHART - Dengue Trends
# ================================
plt.figure(figsize=(14, 8))
top_states = df.groupby('State')['Dengue_Cases'].sum().nlargest(5).index
yearly_data = df[df['State'].isin(top_states)].groupby(['Year', 'State'])['Dengue_Cases'].sum().unstack(fill_value=0)

for i, state in enumerate(top_states):
    if state in yearly_data.columns:
        plt.plot(yearly_data.index, yearly_data[state],
                 marker='o', linewidth=4, markersize=10,
                 label=state, color=colors_modern[i], markerfacecolor='white',
                 markeredgewidth=2, markeredgecolor=colors_modern[i])

plt.title('📈 Dengue Cases Trend Over Time (2005-2024)\nTop 5 Most Affected States',
          fontsize=20, fontweight='bold', pad=30, color='#2C3E50')
plt.xlabel('Year', fontsize=14, fontweight='bold')
plt.ylabel('Number of Dengue Cases', fontsize=14, fontweight='bold')
plt.legend(loc='upper left', fontsize=12, frameon=True, fancybox=True, shadow=True)
plt.grid(True, alpha=0.3, linestyle='--')
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.tight_layout()
plt.show()

# ================================
# CHART 2: HORIZONTAL BAR CHART - Top States
# ================================
plt.figure(figsize=(12, 10))
state_totals = df.groupby('State')['Dengue_Cases'].sum().nlargest(10)

# Create horizontal bar chart
bars = plt.barh(range(len(state_totals)), state_totals.values,
                color=colors_modern[:len(state_totals)], height=0.7,
                edgecolor='white', linewidth=2)

# Add value labels
for i, (bar, value) in enumerate(zip(bars, state_totals.values)):
    plt.text(value + max(state_totals.values) * 0.02, i, f'{value:,}',
             va='center', ha='left', fontweight='bold', fontsize=11)

plt.yticks(range(len(state_totals)), state_totals.index, fontsize=12)
plt.title('🏆 Total Dengue Cases by State (2005-2024)\nTop 10 Most Affected States',
          fontsize=18, fontweight='bold', pad=25, color='#2C3E50')
plt.xlabel('Total Number of Cases', fontsize=14, fontweight='bold')
plt.gca().spines['top'].set_visible(False)
plt.gca().spines['right'].set_visible(False)
plt.tight_layout()
plt.show()

# ================================
# CHART 3: SCATTER PLOT - Rainfall vs Dengue
# ================================
plt.figure(figsize=(12, 8))
scatter_data = df[(df['Annual'] > 0) & (df['Dengue_Cases'] > 0)].copy()

# Create scatter plot with size based on mortality rate
sizes = np.where(scatter_data['Mortality_Rate'] > 0,
                 scatter_data['Mortality_Rate'] * 300 + 50, 50)

scatter = plt.scatter(scatter_data['Annual'], scatter_data['Dengue_Cases'],
                      c=scatter_data['Year'], cmap='viridis', alpha=0.7,
                      s=sizes, edgecolors='white', linewidth=1)

# Add trend line
if len(scatter_data) > 1:
    z = np.polyfit(scatter_data['Annual'], scatter_data['Dengue_Cases'], 1)
    p = np.poly1d(z)
    plt.plot(scatter_data['Annual'], p(scatter_data['Annual']),
             "red", linewidth=3, linestyle='--', alpha=0.8, label='Trend Line')

plt.title('💧 Annual Rainfall vs Dengue Cases\nBubble Size = Mortality Rate',
          fontsize=18, fontweight='bold', pad=25, color='#2C3E50')
plt.xlabel('Annual Rainfall (mm)', fontsize=14, fontweight='bold')
plt.ylabel('Number of Dengue Cases', fontsize=14, fontweight='bold')

# Add colorbar
cbar = plt.colorbar(scatter)
cbar.set_label('Year', fontsize=12, fontweight='bold')

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ================================
# CHART 4: HISTOGRAM - Mortality Rates
# ================================
plt.figure(figsize=(12, 8))
mortality_data = df[df['Mortality_Rate'] > 0]['Mortality_Rate']

# Create histogram with custom styling
n, bins, patches = plt.hist(mortality_data, bins=25, alpha=0.8,
                            edgecolor='white', linewidth=1.5)

# Apply gradient coloring
for i, patch in enumerate(patches):
    patch.set_facecolor(plt.cm.Reds(0.4 + (i / len(patches)) * 0.6))

plt.title('📊 Distribution of Dengue Mortality Rates\nAcross All States and Years',
          fontsize=18, fontweight='bold', pad=25, color='#2C3E50')
plt.xlabel('Mortality Rate (%)', fontsize=14, fontweight='bold')
plt.ylabel('Frequency (Number of Occurrences)', fontsize=14, fontweight='bold')

# Add statistics
mean_mortality = mortality_data.mean()
median_mortality = mortality_data.median()
plt.axvline(mean_mortality, color='red', linestyle='--', linewidth=3,
            label=f'Mean: {mean_mortality:.3f}%')
plt.axvline(median_mortality, color='blue', linestyle='--', linewidth=3,
            label=f'Median: {median_mortality:.3f}%')

plt.legend(fontsize=12)
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.show()

# ================================
# CHART 5: BOX PLOT - Seasonal Rainfall
# ================================
plt.figure(figsize=(14, 8))

# Prepare seasonal data
seasons = ['Winter', 'Pre Monsoon', 'SW Monsoon', 'Post Monsoon']
seasonal_data = []
valid_seasons = []

for season in seasons:
    if season in df.columns:
        season_values = df[df[season] > 0][season].values
        if len(season_values) > 0:
            seasonal_data.append(season_values)
            valid_seasons.append(season)

if seasonal_data:
    # Create box plot
    box_plot = plt.boxplot(seasonal_data, labels=valid_seasons, patch_artist=True,
                           boxprops=dict(linewidth=2),
                           medianprops=dict(linewidth=2, color='red'),
                           whiskerprops=dict(linewidth=2),
                           capprops=dict(linewidth=2))

    # Color the boxes
    for patch, color in zip(box_plot['boxes'], colors_modern[:len(seasonal_data)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

plt.title('🌦️ Seasonal Rainfall Distribution Analysis\nMedian, Quartiles, and Outliers',
          fontsize=18, fontweight='bold', pad=25, color='#2C3E50')
plt.ylabel('Rainfall (mm)', fontsize=14, fontweight='bold')
plt.xlabel('Seasons', fontsize=14, fontweight='bold')
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.show()

# ================================
# CHART 6: PIE CHART - Regional Distribution
# ================================
plt.figure(figsize=(12, 10))

# Get top 8 states and combine others
region_cases = df.groupby('State')['Dengue_Cases'].sum().nlargest(7)
others_total = df.groupby('State')['Dengue_Cases'].sum().sum() - region_cases.sum()

if others_total > 0:
    region_cases['Others'] = others_total

# Create pie chart
colors_pie = colors_modern[:len(region_cases)]
explode = [0.05] * len(region_cases)
explode[0] = 0.1  # Explode the largest slice

wedges, texts, autotexts = plt.pie(region_cases.values,
                                   labels=region_cases.index,
                                   autopct='%1.1f%%',
                                   startangle=90,
                                   explode=explode,
                                   colors=colors_pie,
                                   shadow=True,
                                   textprops={'fontsize': 12, 'fontweight': 'bold'})

# Style the percentage text
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')
    autotext.set_fontsize(11)

plt.title('🥧 Regional Distribution of Total Dengue Cases\n(2005-2024)',
          fontsize=18, fontweight='bold', pad=30, color='#2C3E50')
plt.axis('equal')
plt.tight_layout()
plt.show()

# ================================
# SUMMARY STATISTICS
# ================================
print("\n" + "=" * 60)
print("📊 DENGUE DATA ANALYSIS SUMMARY")
print("=" * 60)
print(f"📈 Total Dengue Cases: {df['Dengue_Cases'].sum():,}")
print(f"💀 Total Deaths: {df['Dengue_Deaths'].sum():,}")
print(f"📍 States/UTs Covered: {df['State'].nunique()}")
print(f"📅 Time Period: {df['Year'].min()}-{df['Year'].max()}")
print(f"💊 Average Mortality Rate: {df[df['Mortality_Rate'] > 0]['Mortality_Rate'].mean():.3f}%")
print(f"🏆 Most Affected State: {df.groupby('State')['Dengue_Cases'].sum().idxmax()}")
print(f"📊 Peak Year: {df.groupby('Year')['Dengue_Cases'].sum().idxmax()}")
print("=" * 60)
print("✅ All visualizations generated successfully!")
print("🎨 Charts created:")
print("   1. 📈 Time Series - Dengue Cases Trend")
print("   2. 🏆 Horizontal Bar - Top Affected States")
print("   3. 💧 Scatter Plot - Rainfall vs Cases")
print("   4. 📊 Histogram - Mortality Rate Distribution")
print("   5. 🌦️ Box Plot - Seasonal Rainfall")
print("   6. 🥧 Pie Chart - Regional Distribution")
print("=" * 60)