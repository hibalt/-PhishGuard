# PhishGuard

Phishing email detection web app using machine learning. Built with Flask and scikit-learn.

## What it does

Users can paste email text and the system classifies it as phishing or legitimate using a trained ML model (TF-IDF + Logistic Regression). It also shows which words contributed to the prediction and highlights suspicious phrases.

## Tech stack

- Python / Flask
- scikit-learn (ML model)
- SQLite + SQLAlchemy
- Bootstrap 5
- Chart.js
- Matplotlib / Seaborn

## Setup

```bash
# install dependencies
pip install -r requirements.txt

# train the model
python ml_model/train_model.py

# set up the database
python init_db.py

# run the app
python app.py
```

Then open http://127.0.0.1:5000

### Default logins

- admin / admin123 (admin role)
- demo / demo123 (regular user)

## Features

- Email phishing detection with confidence scores
- Risk level assessment (Critical/High/Medium/Low/Safe)
- Suspicious indicator detection (urgency, credential harvesting, suspicious links, etc.)
- Highlighted suspicious words in the email text
- User dashboard with charts
- Prediction history
- Admin panel
- Password hashing, CSRF protection, role-based access

## ML model

The model is a scikit-learn Pipeline:
1. TfidfVectorizer (up to 5000 features, unigrams + bigrams)
2. LogisticRegression (C=50.0)

Also trained a Random Forest for comparison. Both get ~93% accuracy on the test set.

## Project structure

```
├── app.py              # flask app
├── models.py           # database models
├── forms.py            # wtforms
├── config.py           # config
├── ml_model/
│   ├── train_model.py  # training script
│   └── phishing_model.pkl
├── utils/
│   ├── indicators.py   # phishing pattern detection
│   └── explainability.py
├── templates/          # html pages
├── static/             # css, js, images
└── database/           # sqlite db
```
