import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("data/credit_data.csv")

print("Original Shape:", df.shape)

# Check for missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Drop rows with missing values (simple approach)
df = df.dropna()

# Convert categorical columns to numbers
label_encoder = LabelEncoder()

for column in df.select_dtypes(include=["object"]).columns:
    df[column] = label_encoder.fit_transform(df[column])

print("\nProcessed Shape:", df.shape)

# Replace 'DEFAULT' with your target column name if different
target_column = "DEFAULT"

X = df.drop(columns=[target_column])
y = df[target_column]

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))
