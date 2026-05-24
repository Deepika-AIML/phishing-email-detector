from flask import Flask, request, render_template
import joblib

# Load model and vectorizer
model = joblib.load("../model/phishing_model.pkl")
vectorizer = joblib.load("../model/vectorizer.pkl")

app = Flask(__name__)

# Home page
@app.route('/')
def home():
    return render_template('index.html')

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    email = request.form['email']
    email_clean = email.lower()
    email_clean = ''.join(c for c in email_clean if c.isalpha() or c.isspace())
    vect = vectorizer.transform([email_clean])
    pred = model.predict(vect)[0]
    result = "Phishing" if pred == 1 else "Legitimate"
    return render_template('index.html', prediction=result)

if __name__ == "__main__":
    app.run(debug=True)
