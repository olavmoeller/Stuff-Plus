import matplotlib.pyplot as plt
import numpy as np

def create_visualization_from_data():
    """
    Create visualization from saved data (if available)
    """
    print("📊 Creating visualization from saved data...")
    
    # You can manually input the RMSE values here if you have them
    # Or load them from a saved file if you saved them
    
    # Example values (replace with actual values from your run):
    rmse_woba = 4.139  # Replace with actual value
    rmse_fip = 3.847     # Replace with actual value  
    rmse_kbb = 3.053     # Replace with actual value
    rmse_xfip = 3.152    # Replace with actual value
    rmse_stuffplus_2024 = 3.564  # Replace with actual value
    
    # Example Stuff+ interval data (replace with actual values):
    # Extract intervals and RMSE values from the output, sorted by interval
    stuff_intervals = [50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800, 850, 900, 950, 1000, 1050, 1100, 1150, 1200, 1250, 1300, 1350, 1400, 1450, 1500, 1550, 1600, 1650, 1700, 1750, 1800, 1850, 1900]
    stuff_rmse_values = [3.590, 2.991, 2.668, 2.501, 2.353, 2.279, 2.191, 2.126, 2.084, 2.044, 2.039, 2.040, 2.027, 2.007, 2.013, 2.013, 2.036, 2.074, 2.111, 2.090, 2.143, 2.127, 2.153, 2.215, 2.275, 2.375, 2.397, 2.474, 2.421, 2.456, 2.258, 2.573, 2.592, 2.593, 2.593, 2.469, 2.469, 2.469]
    
    plt.figure(figsize=(12, 8))
    
    # Plot horizontal lines for 2024 predictors
    colors = ['blue', 'red', 'green', 'orange']
    labels = ['2024 wOBA', '2024 FIP', '2024 K-BB%', '2024 xFIP']
    values = [rmse_woba, rmse_fip, rmse_kbb, rmse_xfip]
    
    for i, (label, value, color) in enumerate(zip(labels, values, colors)):
        if value is not None:
            plt.axhline(y=value, color=color, linestyle='-', linewidth=2, label=f'{label}: {value:.3f}')
    
    # Plot 2024 Stuff+ horizontal line
    if rmse_stuffplus_2024 is not None:
        plt.axhline(y=rmse_stuffplus_2024, color='purple', linestyle='--', linewidth=2, label=f'2024 Stuff+: {rmse_stuffplus_2024:.3f}')
    
    # Plot Stuff+ intervals
    if stuff_intervals and stuff_rmse_values:
        plt.plot(stuff_intervals, stuff_rmse_values, marker='o', color='purple', linewidth=2, label='2025 Stuff+ (intervals)')
    
    plt.xlabel('Pitch Interval (pitches)')
    plt.ylabel('RMSE (ERA scale)')
    plt.title('Predictive Power of Pitching Metrics (Lower RMSE = Better)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig('stuff_evaluation_final.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    create_visualization_from_data() 