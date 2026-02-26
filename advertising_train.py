import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression
# Load dataset
data = pd.read_csv("advertising (1).csv")
X = data[['TV', 'Radio', 'Newspaper']]
y = data['Sales']
# Train model
model = LinearRegression()
model.fit(X, y)
# Save trained model
joblib.dump(model, "model.pkl")
print("Model saved successfully!")