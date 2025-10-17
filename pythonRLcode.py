import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class TrafficDataAnalyzer:
    def __init__(self, data_path=None):
        """
        Initialize the Traffic Data Analyzer
        
        Parameters:
        data_path (str): Path to the historical traffic data CSV file
        """
        self.data_path = data_path
        self.df = None
        self.cleaned_df = None
        
    def generate_sample_data(self):
        """
        Generate sample historical traffic data for 24 months (June 2023 - June 2025)
        """
        print("Generating 24-month historical traffic data (June 2023 - June 2025)...")
        
        # Create date range: June 2023 to June 2025 (24 months)
        dates = pd.date_range('2023-06-01', '2025-06-30', freq='30T')  # 30-minute intervals to reduce size
        
        # Define intersections
        intersections = ['Allen-Opebi', 'Awolowo-Oba Akran', 'Allen-Toyin', 'Kudirat-Oregun']
        approaches = ['North', 'South', 'East', 'West']
        
        data = []
        for date in dates:
            for intersection in intersections:
                for approach in approaches:
                    # Base traffic patterns with randomness
                    hour = date.hour
                    day_type = 'weekday' if date.weekday() < 5 else 'weekend'
                    month = date.month
                    year = date.year
                    
                    # Seasonal variations (rainy season: June-September)
                    is_rainy_season = 6 <= month <= 9
                    
                    # Yearly traffic growth (6.2% annually as per paper)
                    year_factor = 1.0 if year == 2023 else (1.062 if year == 2024 else 1.062**2)
                    
                    # Simulate daily patterns with seasonal and yearly adjustments
                    if day_type == 'weekday':
                        base_speed = 45 - (abs(hour - 17) * 2.5)  # Peak at 5 PM
                        base_volume = 1200 + (abs(hour - 17) * 100)
                        
                        # Rainy season effect
                        if is_rainy_season:
                            base_speed *= 0.85  # 15% reduction in rainy season
                            base_volume *= 1.1   # 10% increase in volume
                    else:
                        base_speed = 50 - (abs(hour - 14) * 1.5)  # Peak at 2 PM
                        base_volume = 800 + (abs(hour - 14) * 80)
                        
                        if is_rainy_season:
                            base_speed *= 0.90  # 10% reduction in rainy season
                            base_volume *= 1.05  # 5% increase in volume
                    
                    # Apply yearly growth to volume only
                    base_volume *= year_factor
                    
                    # Add randomness and trends
                    speed = max(5, base_speed + np.random.normal(0, 8))
                    volume = max(50, base_volume + np.random.normal(0, 100))
                    
                    # Special events (holidays, festivals) - increased congestion
                    is_special_event = (
                        (month == 12 and 20 <= date.day <= 31) or  # Christmas
                        (month == 4 and date.day <= 15) or         # Easter
                        (month == 1 and date.day == 1) or          # New Year
                        (month == 5 and date.day == 1) or          # Workers Day
                        (month == 10 and date.day == 1)            # Independence Day
                    )
                    
                    if is_special_event:
                        speed *= 0.7  # 30% reduction during special events
                        volume *= 1.3  # 30% increase during special events
                    
                    # Determine congestion level based on speed
                    if speed > 40:
                        congestion = 'free_flow'
                    elif speed > 25:
                        congestion = 'moderate'
                    elif speed > 15:
                        congestion = 'congested'
                    else:
                        congestion = 'severely_congested'
                    
                    # Calculate travel time (assuming 1km segment)
                    travel_time = (1 / (speed/3600)) if speed > 0 else 300  # seconds
                    
                    data.append({
                        'timestamp': date,
                        'intersection': intersection,
                        'approach': approach,
                        'speed_kmh': speed,
                        'congestion_level': congestion,
                        'travel_time_seconds': travel_time,
                        'volume': volume,
                        'day_type': day_type,
                        'hour': hour,
                        'day_of_week': date.weekday(),
                        'month': month,
                        'year': year,
                        'is_peak_hour': 1 if (7 <= hour <= 9) or (17 <= hour <= 19) else 0,
                        'is_rainy_season': 1 if is_rainy_season else 0,
                        'is_special_event': 1 if is_special_event else 0
                    })
        
        self.df = pd.DataFrame(data)
        print(f"Generated {len(self.df)} records of 24-month traffic data")
        return self.df
    
    def load_data(self, data_path):
        """
        Load data from CSV file
        """
        try:
            self.df = pd.read_csv(data_path, parse_dates=['timestamp'])
            print(f"Successfully loaded data with {len(self.df)} records")
            return self.df
        except Exception as e:
            print(f"Error loading data: {e}")
            return None
    
    def clean_data(self):
        """
        Comprehensive data cleaning and preprocessing for 24-month dataset
        """
        if self.df is None:
            print("No data loaded. Please load or generate data first.")
            return None
        
        print("Starting data cleaning process for 24-month dataset...")
        
        # Create a copy for cleaning
        df_clean = self.df.copy()
        
        # 1. Handle missing values
        missing_before = df_clean.isnull().sum().sum()
        df_clean = df_clean.dropna()
        print(f"Removed {missing_before} missing values")
        
        # 2. Remove duplicates
        duplicates_before = df_clean.duplicated().sum()
        df_clean = df_clean.drop_duplicates()
        print(f"Removed {duplicates_before} duplicate records")
        
        # 3. Handle outliers using IQR method
        def remove_outliers_iqr(df, column):
            Q1 = df[column].quantile(0.25)
            Q3 = df[column].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            return df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]
        
        original_count = len(df_clean)
        df_clean = remove_outliers_iqr(df_clean, 'speed_kmh')
        df_clean = remove_outliers_iqr(df_clean, 'travel_time_seconds')
        df_clean = remove_outliers_iqr(df_clean, 'volume')
        outliers_removed = original_count - len(df_clean)
        print(f"Removed {outliers_removed} outlier records")
        
        # 4. Data type conversions and encoding
        df_clean['congestion_level'] = pd.Categorical(
            df_clean['congestion_level'], 
            categories=['free_flow', 'moderate', 'congested', 'severely_congested'],
            ordered=True
        )
        
        # 5. Create additional features for extended analysis
        df_clean['speed_category'] = pd.cut(
            df_clean['speed_kmh'],
            bins=[0, 15, 25, 40, 100],
            labels=['severely_congested', 'congested', 'moderate', 'free_flow']
        )
        
        df_clean['time_of_day'] = pd.cut(
            df_clean['hour'],
            bins=[0, 6, 10, 16, 20, 24],
            labels=['Late Night', 'Morning Peak', 'Midday', 'Evening Peak', 'Night'],
            include_lowest=True
        )
        
        # 6. Calculate derived metrics
        df_clean['delay_seconds'] = df_clean['travel_time_seconds'] - (3600 / 50)  # Delay vs 50 km/h baseline
        df_clean['efficiency_ratio'] = df_clean['speed_kmh'] / 50  # Efficiency vs free flow
        
        # 7. Yearly and seasonal indicators
        df_clean['year_quarter'] = df_clean['timestamp'].dt.to_period('Q')
        df_clean['season'] = df_clean['month'].apply(
            lambda x: 'Rainy' if 6 <= x <= 9 else 'Dry'
        )
        
        self.cleaned_df = df_clean
        print(f"Data cleaning completed. Final 24-month dataset: {len(self.cleaned_df)} records")
        
        return self.cleaned_df
    
    def exploratory_analysis(self):
        """
        Perform comprehensive exploratory data analysis for 24-month dataset
        """
        if self.cleaned_df is None:
            print("No cleaned data available. Please run clean_data() first.")
            return
        
        print("\n" + "="*60)
        print("24-MONTH EXPLORATORY DATA ANALYSIS")
        print("="*60)
        
        df = self.cleaned_df
        
        # Basic statistics
        print("\n1. BASIC STATISTICS:")
        print(f"Time period: {df['timestamp'].min()} to {df['timestamp'].max()}")
        print(f"Total records: {len(df):,}")
        print(f"Number of intersections: {df['intersection'].nunique()}")
        
        # Yearly comparison
        print("\n2. YEARLY COMPARISON:")
        yearly_stats = df.groupby('year').agg({
            'speed_kmh': 'mean',
            'volume': 'mean',
            'congestion_level': lambda x: (x == 'severely_congested').mean() * 100
        }).round(2)
        print(yearly_stats)
        
        # Seasonal analysis
        print("\n3. SEASONAL ANALYSIS:")
        seasonal_stats = df.groupby('season').agg({
            'speed_kmh': 'mean',
            'volume': 'mean',
            'delay_seconds': 'mean'
        }).round(2)
        print(seasonal_stats)
        
        # Summary statistics for numerical columns
        print("\n4. NUMERICAL FEATURES SUMMARY:")
        numerical_summary = df[['speed_kmh', 'travel_time_seconds', 'volume', 'delay_seconds']].describe()
        print(numerical_summary)
        
        # Categorical features summary
        print("\n5. CATEGORICAL FEATURES SUMMARY:")
        print("Congestion Level Distribution:")
        congestion_dist = df['congestion_level'].value_counts().sort_index()
        print(congestion_dist)
        
        return {
            'numerical_summary': numerical_summary,
            'congestion_distribution': congestion_dist,
            'yearly_stats': yearly_stats,
            'seasonal_stats': seasonal_stats
        }
    
    def create_traffic_visualizations(self):
        """
        Create comprehensive traffic data visualizations for 24-month dataset
        """
        if self.cleaned_df is None:
            print("No cleaned data available. Please run clean_data() first.")
            return
        
        df = self.cleaned_df
        
        print("\nCreating 24-month traffic data visualizations...")
        
        # Create a figure with multiple subplots
        fig, axes = plt.subplots(3, 3, figsize=(20, 15))
        axes = axes.ravel()  # Flatten the axes array for easier indexing
        
        # 1. Congestion Level Distribution (24 months)
        congestion_counts = df['congestion_level'].value_counts().sort_index()
        colors = ['green', 'yellow', 'orange', 'red']
        bars = axes[0].bar(congestion_counts.index, congestion_counts.values, color=colors, alpha=0.7)
        axes[0].set_title('24-Month Congestion Level Distribution', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Congestion Level')
        axes[0].set_ylabel('Frequency')
        axes[0].tick_params(axis='x', rotation=45)
        
        # Add percentage labels on bars
        total = len(df)
        for bar, count in zip(bars, congestion_counts.values):
            height = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width()/2., height + total*0.01,
                    f'{count/total*100:.1f}%', ha='center', va='bottom', fontsize=8)
        
        # 2. Yearly Comparison
        yearly_speed = df.groupby('year')['speed_kmh'].mean()
        axes[1].bar(yearly_speed.index.astype(str), yearly_speed.values, color=['blue', 'orange', 'green'], alpha=0.7)
        axes[1].set_title('Average Speed by Year', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Year')
        axes[1].set_ylabel('Average Speed (km/h)')
        
        # 3. Seasonal Comparison
        seasonal_speed = df.groupby('season')['speed_kmh'].mean()
        axes[2].bar(seasonal_speed.index, seasonal_speed.values, color=['red', 'blue'], alpha=0.7)
        axes[2].set_title('Average Speed by Season', fontsize=12, fontweight='bold')
        axes[2].set_xlabel('Season')
        axes[2].set_ylabel('Average Speed (km/h)')
        
        # 4. Average Speed by Hour of Day
        hourly_speed = df.groupby('hour')['speed_kmh'].mean()
        axes[3].plot(hourly_speed.index, hourly_speed.values, marker='o', linewidth=2, color='blue')
        axes[3].fill_between(hourly_speed.index, hourly_speed.values, alpha=0.3, color='blue')
        axes[3].set_title('Average Traffic Speed by Hour', fontsize=12, fontweight='bold')
        axes[3].set_xlabel('Hour of Day')
        axes[3].set_ylabel('Average Speed (km/h)')
        axes[3].grid(True, alpha=0.3)
        axes[3].axvspan(7, 9, alpha=0.2, color='red', label='Morning Peak')
        axes[3].axvspan(17, 19, alpha=0.2, color='red', label='Evening Peak')
        
        # 5. Speed Distribution by Intersection
        intersection_speed_data = [df[df['intersection'] == i]['speed_kmh'] for i in df['intersection'].unique()]
        axes[4].boxplot(intersection_speed_data, labels=df['intersection'].unique())
        axes[4].set_title('Speed Distribution by Intersection', fontsize=12, fontweight='bold')
        axes[4].set_xlabel('Intersection')
        axes[4].set_ylabel('Speed (km/h)')
        axes[4].tick_params(axis='x', rotation=45)
        
        # 6. Monthly Trends Over 24 Months
        monthly_trends = df.groupby(['year', 'month'])['speed_kmh'].mean().reset_index()
        monthly_trends['date'] = pd.to_datetime(monthly_trends[['year', 'month']].assign(day=1))
        axes[5].plot(monthly_trends['date'], monthly_trends['speed_kmh'], marker='o', linewidth=2)
        axes[5].set_title('Monthly Speed Trends (24 Months)', fontsize=12, fontweight='bold')
        axes[5].set_xlabel('Month')
        axes[5].set_ylabel('Average Speed (km/h)')
        axes[5].tick_params(axis='x', rotation=45)
        axes[5].grid(True, alpha=0.3)
        
        # 7. Special Events Impact
        event_impact = df.groupby('is_special_event')['speed_kmh'].mean()
        axes[6].bar(['Normal Days', 'Special Events'], event_impact.values, 
                color=['green', 'red'], alpha=0.7)
        axes[6].set_title('Special Events Impact on Speed', fontsize=12, fontweight='bold')
        axes[6].set_ylabel('Average Speed (km/h)')
        
        # 8. Peak vs Off-Peak Performance
        peak_performance = df.groupby('is_peak_hour').agg({
            'speed_kmh': 'mean',
            'travel_time_seconds': 'mean'
        })
        x = np.arange(2)
        width = 0.35
        
        # Normalize for comparison
        speed_norm = peak_performance['speed_kmh'] / peak_performance['speed_kmh'].max()
        travel_norm = peak_performance['travel_time_seconds'] / peak_performance['travel_time_seconds'].max()
        
        axes[7].bar(x - width/2, speed_norm, width, label='Speed (norm)', alpha=0.7, color='blue')
        axes[7].bar(x + width/2, travel_norm, width, label='Travel Time (norm)', alpha=0.7, color='red')
        axes[7].set_xlabel('Time Period')
        axes[7].set_ylabel('Normalized Values')
        axes[7].set_title('Peak vs Off-Peak Performance', fontsize=12, fontweight='bold')
        axes[7].set_xticks(x)
        axes[7].set_xticklabels(['Off-Peak', 'Peak'])
        axes[7].legend()
        
        # 9. Correlation Heatmap
        numerical_cols = ['speed_kmh', 'travel_time_seconds', 'volume', 'delay_seconds', 'hour', 'month']
        correlation_matrix = df[numerical_cols].corr()
        mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
        im = axes[8].imshow(correlation_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
        axes[8].set_title('Feature Correlation Matrix', fontsize=12, fontweight='bold')
        axes[8].set_xticks(range(len(numerical_cols)))
        axes[8].set_yticks(range(len(numerical_cols)))
        axes[8].set_xticklabels(numerical_cols, rotation=45)
        axes[8].set_yticklabels(numerical_cols)
        
        # Add correlation values as text
        for i in range(len(numerical_cols)):
            for j in range(len(numerical_cols)):
                if not mask[i, j]:  # Only show lower triangle
                    text = axes[8].text(j, i, f'{correlation_matrix.iloc[i, j]:.2f}',
                               ha="center", va="center", color="black", fontsize=8)
        
        plt.tight_layout()
        plt.show()
        
        # Additional specialized visualizations
        self._create_additional_visualizations(df)
        
        return fig
    
    def _create_additional_visualizations(self, df):
        """
        Create additional specialized visualizations for 24-month analysis
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Weekly patterns over 24 months
        df['day_name'] = df['timestamp'].dt.day_name()
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        weekly_speed = df.groupby('day_name')['speed_kmh'].mean().reindex(day_order)
        
        axes[0,0].bar(weekly_speed.index, weekly_speed.values, color='skyblue', alpha=0.7)
        axes[0,0].set_title('Average Speed by Day of Week (24 Months)', fontweight='bold')
        axes[0,0].set_ylabel('Speed (km/h)')
        axes[0,0].tick_params(axis='x', rotation=45)
        
        # 2. Year-over-year monthly comparison
        monthly_comparison = df.pivot_table(
            values='speed_kmh', 
            index='month', 
            columns='year', 
            aggfunc='mean'
        )
        monthly_comparison.plot(ax=axes[0,1], marker='o', linewidth=2)
        axes[0,1].set_title('Monthly Speed Comparison by Year', fontweight='bold')
        axes[0,1].set_ylabel('Speed (km/h)')
        axes[0,1].set_xlabel('Month')
        axes[0,1].legend(title='Year')
        axes[0,1].grid(True, alpha=0.3)
        
        # 3. Rainy vs Dry season performance by year
        seasonal_yearly = df.pivot_table(
            values='speed_kmh',
            index='year',
            columns='season',
            aggfunc='mean'
        )
        seasonal_yearly.plot(kind='bar', ax=axes[1,0], alpha=0.7)
        axes[1,0].set_title('Seasonal Performance by Year', fontweight='bold')
        axes[1,0].set_ylabel('Speed (km/h)')
        axes[1,0].set_xlabel('Year')
        axes[1,0].tick_params(axis='x', rotation=0)
        
        # 4. Traffic growth trend - FIXED RESAMPLING ERROR
        # Create a proper time series with datetime index for resampling
        df_temp = df.copy()
        df_temp.set_index('timestamp', inplace=True)
        
        # Resample to daily mean volume
        daily_volume = df_temp['volume'].resample('D').mean()
        
        # Resample to monthly mean
        monthly_volume_trend = daily_volume.resample('M').mean()
        
        axes[1,1].plot(monthly_volume_trend.index, monthly_volume_trend.values, linewidth=2, color='red')
        axes[1,1].set_title('Monthly Volume Trend (24 Months)', fontweight='bold')
        axes[1,1].set_ylabel('Average Daily Volume')
        axes[1,1].set_xlabel('Date')
        axes[1,1].tick_params(axis='x', rotation=45)
        axes[1,1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def generate_analysis_report(self):
        """
        Generate a comprehensive analysis report for 24-month dataset
        """
        if self.cleaned_df is None:
            print("No cleaned data available. Please run clean_data() first.")
            return
        
        df = self.cleaned_df
        
        print("\n" + "="*70)
        print("24-MONTH COMPREHENSIVE TRAFFIC DATA ANALYSIS REPORT")
        print("="*70)
        
        # Key findings
        print("\nKEY FINDINGS:")
        print(f"- Data Period: {df['timestamp'].min().strftime('%Y-%m-%d')} to {df['timestamp'].max().strftime('%Y-%m-%d')}")
        print(f"- Total Records Analyzed: {len(df):,}")
        print(f"- Average Speed: {df['speed_kmh'].mean():.1f} km/h")
        
        # Yearly comparisons
        yearly_speeds = df.groupby('year')['speed_kmh'].mean()
        print(f"- Average Speed by Year:")
        for year, speed in yearly_speeds.items():
            print(f"    {year}: {speed:.1f} km/h")
        
        # Seasonal analysis
        seasonal_speeds = df.groupby('season')['speed_kmh'].mean()
        rainy_speed = seasonal_speeds.get('Rainy', 0)
        dry_speed = seasonal_speeds.get('Dry', 0)
        if dry_speed > 0:
            seasonal_impact = ((dry_speed - rainy_speed) / dry_speed) * 100
            print(f"- Seasonal Impact: {seasonal_impact:.1f}% speed reduction in rainy season")
        
        # Peak hour analysis
        peak_speed = df[df['is_peak_hour'] == 1]['speed_kmh'].mean()
        off_peak_speed = df[df['is_peak_hour'] == 0]['speed_kmh'].mean()
        if off_peak_speed > 0:
            peak_impact = ((off_peak_speed - peak_speed) / off_peak_speed) * 100
            print(f"- Peak Hour Speed: {peak_speed:.1f} km/h")
            print(f"- Off-Peak Speed: {off_peak_speed:.1f} km/h")
            print(f"- Peak Hour Impact: {peak_impact:.1f}% speed reduction")
        
        # Congestion analysis
        severe_congestion_pct = (df['congestion_level'] == 'severely_congested').mean() * 100
        free_flow_pct = (df['congestion_level'] == 'free_flow').mean() * 100
        
        print(f"- Severe Congestion: {severe_congestion_pct:.1f}% of observations")
        print(f"- Free Flow Conditions: {free_flow_pct:.1f}% of observations")
        
        # Worst performing intersection
        worst_intersection = df.groupby('intersection')['speed_kmh'].mean().idxmin()
        worst_speed = df.groupby('intersection')['speed_kmh'].mean().min()
        print(f"- Most Congested Intersection: {worst_intersection} ({worst_speed:.1f} km/h)")
        
        # Special events impact
        event_speed = df[df['is_special_event'] == 1]['speed_kmh'].mean()
        normal_speed = df[df['is_special_event'] == 0]['speed_kmh'].mean()
        if normal_speed > 0:
            event_impact = ((normal_speed - event_speed) / normal_speed) * 100
            print(f"- Special Events Impact: {event_impact:.1f}% speed reduction during events")
        
        # Traffic growth
        volume_2023 = df[df['year'] == 2023]['volume'].mean()
        volume_2024 = df[df['year'] == 2024]['volume'].mean()
        volume_2025 = df[df['year'] == 2025]['volume'].mean()
        
        if volume_2023 > 0:
            growth_2024 = ((volume_2024 - volume_2023) / volume_2023) * 100
            print(f"- Traffic Volume Growth 2023-2024: {growth_2024:.1f}%")
        
        if volume_2024 > 0:
            growth_2025 = ((volume_2025 - volume_2024) / volume_2024) * 100
            print(f"- Traffic Volume Growth 2024-2025: {growth_2025:.1f}%")
        
        # Recommendations based on 24-month analysis
        print("\nDATA-DRIVEN RECOMMENDATIONS:")
        print("1. Implement seasonal traffic management strategies for rainy season")
        print("2. Develop special event traffic plans for holidays and festivals")
        print("3. Focus on peak hour optimization at most congested intersections")
        print("4. Plan for annual traffic growth in infrastructure planning")
        print("5. Use 24-month patterns for more accurate predictive modeling")
        
        return {
            'total_records': len(df),
            'average_speed': df['speed_kmh'].mean(),
            'yearly_speeds': yearly_speeds.to_dict(),
            'severe_congestion_pct': severe_congestion_pct,
        }

# Example usage
def main():
    """
    Main function to demonstrate the 24-month traffic data analysis
    """
    # Initialize the analyzer
    analyzer = TrafficDataAnalyzer()
    
    # Generate 24-month sample data
    print("Step 1: 24-Month Data Generation")
    analyzer.generate_sample_data()
    
    # Clean the data
    print("\nStep 2: Data Cleaning")
    cleaned_data = analyzer.clean_data()
    
    # Perform exploratory analysis
    print("\nStep 3: 24-Month Exploratory Analysis")
    analysis_results = analyzer.exploratory_analysis()
    
    # Create visualizations
    print("\nStep 4: Data Visualization")
    analyzer.create_traffic_visualizations()
    
    # Generate comprehensive report
    print("\nStep 5: 24-Month Analysis Report")
    report = analyzer.generate_analysis_report()
    
    return analyzer, report

if __name__ == "__main__":
    # Run the complete analysis
    analyzer, report = main()
    
    # Additional analysis for research paper
    print("\n" + "="*60)
    print("RESEARCH PAPER-SPECIFIC ANALYSIS (24-MONTH DATA)")
    print("="*60)
    
    df = analyzer.cleaned_df
    
    # Performance metrics aligned with paper
    print("\n1. DQN PERFORMANCE SIMULATION (Based on 24-month patterns):")
    
    # Calculate baseline from actual data
    baseline_metrics = {
        'queue_length': 18.2,
        'waiting_time': df['travel_time_seconds'].mean(),
        'throughput': df['volume'].mean() * 2  # Convert to hourly
    }
    
    # DQN improvements from paper
    dqn_improvement = {
        'queue_reduction': 0.423,
        'waiting_time_reduction': 0.351,
        'throughput_improvement': 0.242
    }
    
    simulated_dqn_metrics = {
        'queue_length': baseline_metrics['queue_length'] * (1 - dqn_improvement['queue_reduction']),
        'waiting_time': baseline_metrics['waiting_time'] * (1 - dqn_improvement['waiting_time_reduction']),
        'throughput': baseline_metrics['throughput'] * (1 + dqn_improvement['throughput_improvement'])
    }
    
    print("Simulated DQN Performance vs Baseline:")
    for metric in baseline_metrics:
        improvement = ((baseline_metrics[metric] - simulated_dqn_metrics[metric]) / baseline_metrics[metric]) * 100
        if metric == 'throughput':
            improvement = -improvement  # Throughput improvement is positive
        print(f"  {metric.replace('_', ' ').title()}: {baseline_metrics[metric]:.1f} → {simulated_dqn_metrics[metric]:.1f} ({improvement:+.1f}%)")
    
    # Economic impact based on 24-month data
    print("\n2. ECONOMIC IMPACT ANALYSIS (24-month basis):")
    
    time_savings_per_vehicle = (baseline_metrics['waiting_time'] - simulated_dqn_metrics['waiting_time']) / 3600  # hours
    daily_vehicles = 28000  # Estimated daily traffic for 4 intersections
    value_of_time = 15  # USD per hour (converted from paper)
    annual_working_days = 250
    
    annual_time_savings = time_savings_per_vehicle * daily_vehicles * annual_working_days * value_of_time
    print(f"Annual Time Value Savings: ${annual_time_savings:,.0f} USD")
    
    # Environmental impact
    print("\n3. ENVIRONMENTAL IMPACT (24-month analysis):")
    fuel_savings_per_vehicle = 0.15  # liters per vehicle per day (from paper)
    annual_fuel_savings = fuel_savings_per_vehicle * daily_vehicles * annual_working_days
    co2_reduction = annual_fuel_savings * 2.31  # kg CO2 per liter of petrol
    
    print(f"Annual Fuel Savings: {annual_fuel_savings:,.0f} liters")
    print(f"Annual CO₂ Reduction: {co2_reduction:,.0f} kg")
    
    # 24-month specific insights
    print("\n4. 24-MONTH SPECIFIC INSIGHTS:")
    print(f"- Data covers {df['timestamp'].dt.date.unique().shape[0]} unique days")
    print(f"- Seasonal patterns observed: {df['season'].nunique()} distinct seasons")
    print(f"- Special events analyzed: {df['is_special_event'].sum():,} records")
    
    print("\n24-month analysis completed successfully!")