import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

# Load dataset
df = pd.read_csv("data/phishing_email.csv")

# Step 1: Clean text
# Convert to lowercase
df['text_clean'] = df['text_combined'].str.lower()

# Optional: remove numbers and special characters (simple version)
df['text_clean'] = df['text_clean'].str.replace(r'[^a-z\s]', '', regex=True)

# Step 2: Split into features and labels
X = df['text_clean']
y = df['label']

# Step 3: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: Convert text to numbers using TF-IDF
vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X_train_vect = vectorizer.fit_transform(X_train)
X_test_vect = vectorizer.transform(X_test)

print("Text cleaned and converted to numbers!")
print("Training set shape:", X_train_vect.shape)
print("Test set shape:", X_test_vect.shape)
