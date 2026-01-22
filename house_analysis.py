"""
House Price Analysis and Prediction Report Generator
This script performs comprehensive analysis on house price data and generates a detailed report.
It includes robust handling for non-numeric data and categorical variables.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')
# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
def load_and_preprocess_data(filepath):
    """Load the house prices dataset and preprocess it"""
    print("=" * 80)
    print("HOUSE PRICE ANALYSIS REPORT")
    print("=" * 80)
    print(f"\n📁 Loading data from: {filepath}\n")
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"❌ Error: File '{filepath}' not found.")
        print("Please ensure the CSV file is in the same directory as this script.")
        exit(1)
        
    print(f"✓ Successfully loaded {len(df)} records with {len(df.columns)} features")
    
    # Preprocessing: Convert 'yes'/'no' to 1/0
    print("\n🧹 Preprocessing Data...")
    binary_map = {'yes': 1, 'no': 0, 'Yes': 1, 'No': 0}
    
    # Identify object columns
    object_cols = df.select_dtypes(include=['object']).columns
    if len(object_cols) > 0:
        print(f"   • Found {len(object_cols)} text columns: {list(object_cols)}")
        
        for col in object_cols:
            # Check if column contains only yes/no values (ignoring naan)
            unique_vals = set(df[col].dropna().unique())
            if unique_vals.issubset({'yes', 'no', 'Yes', 'No'}):
                print(f"   • Converting '{col}' from yes/no to 1/0")
                df[col] = df[col].map(binary_map)
            else:
                print(f"   • One-hot encoding categorical column: '{col}'")
                # For other categorical columns, use Label Encoding for simplicity in correlation
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                
    return df
def data_overview(df):
    """Display basic information about the dataset"""
    print("\n" + "=" * 80)
    print("1. DATA OVERVIEW")
    print("=" * 80)
    
    print("\n📊 Dataset Shape:", df.shape)
    print("\n📋 Column Names and Types:")
    print(df.dtypes)
    
    print("\n📈 First 5 Records:")
    print(df.head())
    
    print("\n🔍 Missing Values:")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("✓ No missing values found!")
    else:
        print(missing[missing > 0])
    
    # Fill missing values with median for numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if df[numeric_cols].isnull().any().any():
        print("\n🔧 Filling missing numeric values with median...")
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
        
    return df
def statistical_summary(df):
    """Generate statistical summary of the dataset"""
    print("\n" + "=" * 80)
    print("2. STATISTICAL SUMMARY")
    print("=" * 80)
    
    print("\n📊 Descriptive Statistics:")
    print(df.describe().round(2))
    
    print("\n💰 Price Statistics:")
    print(f"  • Average Price: ${df['price'].mean():,.2f}")
    print(f"  • Median Price: ${df['price'].median():,.2f}")
    print(f"  • Min Price: ${df['price'].min():,.2f}")
    print(f"  • Max Price: ${df['price'].max():,.2f}")
    print(f"  • Price Range: ${df['price'].max() - df['price'].min():,.2f}")
    print(f"  • Standard Deviation: ${df['price'].std():,.2f}")
    
    return df
def correlation_analysis(df):
    """Analyze correlations with price"""
    print("\n" + "=" * 80)
    print("3. CORRELATION ANALYSIS")
    print("=" * 80)
    
    # Calculate correlations with price - explicit numeric_only=True for robustness
    numeric_df = df.select_dtypes(include=[np.number])
    correlations = numeric_df.corr()['price'].sort_values(ascending=False)
    
    print("\n🔗 Top Features Correlated with Price:")
    print(correlations.head(10))
    
    # Create correlation heatmap
    plt.figure(figsize=(14, 10))
    # Use numeric only for heatmap to avoid string errors
    correlation_matrix = numeric_df.corr()
    sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=1)
    plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
    print("\n✓ Saved: correlation_heatmap.png")
    plt.close()
    
    return correlations
def visualize_distributions(df):
    """Create distribution visualizations"""
    print("\n" + "=" * 80)
    print("4. DATA VISUALIZATIONS")
    print("=" * 80)
    
    try:
        # Price distribution
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Price histogram
        axes[0, 0].hist(df['price'], bins=30, color='skyblue', edgecolor='black', alpha=0.7)
        axes[0, 0].set_xlabel('Price ($)', fontsize=12)
        axes[0, 0].set_ylabel('Frequency', fontsize=12)
        axes[0, 0].set_title('Price Distribution', fontsize=14, fontweight='bold')
        axes[0, 0].axvline(df['price'].mean(), color='red', linestyle='--', 
                           label=f'Mean: ${df["price"].mean():,.0f}')
        axes[0, 0].legend()
        
        # Determine best columns for other plots based on availability
        # Need to find somewhat categorical columns with few unique values
        potential_bed = [col for col in df.columns if 'bed' in col.lower() or 'room' in col.lower()]
        bed_col = potential_bed[0] if potential_bed else None
        
        if bed_col:
            # Bedrooms vs Price
            bedroom_avg = df.groupby(bed_col)['price'].mean().sort_index()
            # If too many categories, limit to top 10
            if len(bedroom_avg) > 15:
                bedroom_avg = bedroom_avg.head(15)
                
            axes[0, 1].bar(bedroom_avg.index.astype(str), bedroom_avg.values, color='coral', edgecolor='black', alpha=0.7)
            axes[0, 1].set_xlabel(bed_col, fontsize=12)
            axes[0, 1].set_ylabel('Average Price ($)', fontsize=12)
            axes[0, 1].set_title(f'Avg Price by {bed_col}', fontsize=14, fontweight='bold')
        else:
            axes[0, 1].text(0.5, 0.5, "No bedroom/room column found", ha='center')
        # Square footage vs Price
        potential_sqft = [col for col in df.columns if 'sqft' in col.lower() or 'area' in col.lower()]
        sqft_col = potential_sqft[0] if potential_sqft else None
        
        if sqft_col:
            axes[1, 0].scatter(df[sqft_col], df['price'], alpha=0.6, color='green', edgecolors='black')
            axes[1, 0].set_xlabel(f'{sqft_col}', fontsize=12)
            axes[1, 0].set_ylabel('Price ($)', fontsize=12)
            axes[1, 0].set_title(f'Price vs {sqft_col}', fontsize=14, fontweight='bold')
        else:
            axes[1, 0].text(0.5, 0.5, "No area/sqft column found", ha='center')
        
        # Grade vs Price (or just correlation with index if no grade)
        potential_grade = [col for col in df.columns if 'grade' in col.lower() or 'quality' in col.lower() or 'story' in col.lower() or 'stories' in col.lower()]
        grade_col = potential_grade[0] if potential_grade else None
        
        if grade_col:
            grade_avg = df.groupby(grade_col)['price'].mean().sort_index()
            axes[1, 1].plot(grade_avg.index.astype(str), grade_avg.values, marker='o', linewidth=2, 
                            markersize=8, color='purple')
            axes[1, 1].set_xlabel(grade_col, fontsize=12)
            axes[1, 1].set_ylabel('Average Price ($)', fontsize=12)
            axes[1, 1].set_title(f'Avg Price by {grade_col}', fontsize=14, fontweight='bold')
            axes[1, 1].grid(True, alpha=0.3)
        else:
             axes[1, 1].text(0.5, 0.5, "No grade/quality column found", ha='center')
        
        plt.tight_layout()
        plt.savefig('price_distributions.png', dpi=300, bbox_inches='tight')
        print("\n✓ Saved: price_distributions.png")
        plt.close()
    except Exception as e:
        print(f"\n⚠️ Could not generate some visualizations: {e}")
def feature_importance_analysis(df):
    """Analyze feature importance using Random Forest"""
    print("\n" + "=" * 80)
    print("5. FEATURE IMPORTANCE ANALYSIS")
    print("=" * 80)
    
    # Prepare data - ensure all data is numeric
    numeric_df = df.select_dtypes(include=[np.number])
    X = numeric_df.drop(['price'], axis=1)
    y = df['price']
    
    # Train Random Forest
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X, y)
    
    # Get feature importance
    importance_df = pd.DataFrame({
        'feature': X.columns,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\n🎯 Feature Importance Ranking:")
    for idx, row in importance_df.head(10).iterrows():
        print(f"  {row['feature']:20s}: {row['importance']:.4f}")
    
    # Visualize feature importance
    plt.figure(figsize=(12, 8))
    top_features = importance_df.head(15)
    plt.barh(range(len(top_features)), top_features['importance'], color='teal', edgecolor='black')
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.xlabel('Importance Score', fontsize=12)
    plt.title('Top 15 Feature Importance (Random Forest)', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    print("\n✓ Saved: feature_importance.png")
    plt.close()
    
    return importance_df
def build_prediction_models(df):
    """Build and evaluate prediction models"""
    print("\n" + "=" * 80)
    print("6. PREDICTIVE MODELING")
    print("=" * 80)
    
    # Prepare data - explicitly select only numeric columns
    numeric_df = df.select_dtypes(include=[np.number])
    X = numeric_df.drop(['price'], axis=1)
    y = df['price']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"\n📊 Training set size: {len(X_train)} samples")
    print(f"📊 Test set size: {len(X_test)} samples")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Linear Regression
    print("\n🤖 Training Linear Regression Model...")
    lr_model = LinearRegression()
    lr_model.fit(X_train_scaled, y_train)
    lr_pred = lr_model.predict(X_test_scaled)
    
    lr_mse = mean_squared_error(y_test, lr_pred)
    lr_rmse = np.sqrt(lr_mse)
    lr_mae = mean_absolute_error(y_test, lr_pred)
    lr_r2 = r2_score(y_test, lr_pred)
    
    print(f"  • RMSE: ${lr_rmse:,.2f}")
    print(f"  • MAE: ${lr_mae:,.2f}")
    print(f"  • R² Score: {lr_r2:.4f}")
    
    # Random Forest
    print("\n🌲 Training Random Forest Model...")
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    
    rf_mse = mean_squared_error(y_test, rf_pred)
    rf_rmse = np.sqrt(rf_mse)
    rf_mae = mean_absolute_error(y_test, rf_pred)
    rf_r2 = r2_score(y_test, rf_pred)
    
    print(f"  • RMSE: ${rf_rmse:,.2f}")
    print(f"  • MAE: ${rf_mae:,.2f}")
    print(f"  • R² Score: {rf_r2:.4f}")
    
    # Model comparison
    print("\n📊 Model Comparison:")
    comparison_df = pd.DataFrame({
        'Model': ['Linear Regression', 'Random Forest'],
        'RMSE': [lr_rmse, rf_rmse],
        'MAE': [lr_mae, rf_mae],
        'R² Score': [lr_r2, rf_r2]
    })
    print(comparison_df.to_string(index=False))
    
    # Visualize predictions
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Linear Regression predictions
    axes[0].scatter(y_test, lr_pred, alpha=0.6, color='blue', edgecolors='black')
    axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
                 'r--', lw=2, label='Perfect Prediction')
    axes[0].set_xlabel('Actual Price ($)', fontsize=12)
    axes[0].set_ylabel('Predicted Price ($)', fontsize=12)
    axes[0].set_title(f'Linear Regression (R²={lr_r2:.3f})', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Random Forest predictions
    axes[1].scatter(y_test, rf_pred, alpha=0.6, color='green', edgecolors='black')
    axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
                 'r--', lw=2, label='Perfect Prediction')
    axes[1].set_xlabel('Actual Price ($)', fontsize=12)
    axes[1].set_ylabel('Predicted Price ($)', fontsize=12)
    axes[1].set_title(f'Random Forest (R²={rf_r2:.3f})', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('model_predictions.png', dpi=300, bbox_inches='tight')
    print("\n✓ Saved: model_predictions.png")
    plt.close()
    
    return comparison_df
def generate_insights(df, correlations):
    """Generate key insights from the analysis"""
    print("\n" + "=" * 80)
    print("7. KEY INSIGHTS & RECOMMENDATIONS")
    print("=" * 80)
    
    print("\n💡 Key Findings:")
    
    # Top correlated features
    top_corr = correlations.head(6)[1:]  # Exclude price itself
    print(f"\n1. Most Important Price Factors:")
    for feature, corr in top_corr.items():
        print(f"   • {feature}: {corr:.3f} correlation")
    
    # Try to find sqft column for price per sqft
    potential_sqft = [col for col in df.columns if 'sqft' in col.lower() or 'area' in col.lower()]
    if potential_sqft:
        sqft_col = potential_sqft[0]
        df['price_per_sqft'] = df['price'] / df[sqft_col]
        avg_price_per_sqft = df['price_per_sqft'].mean()
        print(f"\n2. Average Price per {sqft_col}: ${avg_price_per_sqft:.2f}")
    
    print("\n📌 Recommendations:")
    print("   • Focus on properties with features that have high positive correlation")
    print("   • Automated analysis adjusted for available data columns")
    print("   • Check the Correlation Heatmap to see how features relate")
def main():
    """Main execution function"""
    # Load data
    df = load_and_preprocess_data('house_prices.csv')
    
    # Run analyses
    data_overview(df)
    statistical_summary(df)
    correlations = correlation_analysis(df)
    visualize_distributions(df)
    feature_importance_analysis(df)
    build_prediction_models(df)
    generate_insights(df, correlations)
    
    print("\n" + "=" * 80)
    print("✅ ANALYSIS COMPLETE!")
    print("=" * 80)
    print("\n📁 Generated Files:")
    print("   • correlation_heatmap.png")
    print("   • price_distributions.png")
    print("   • feature_importance.png")
    print("   • model_predictions.png")
    print("\n" + "=" * 80)
if __name__ == "__main__":
    main()