"""
Database models - User and Prediction tables.
"""

from datetime import datetime
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash

db = SQLAlchemy()


class User(UserMixin, db.Model):
    """
    User model for authentication and role-based access control.

    Attributes:
        id: Primary key.
        username: Unique username (3–80 chars).
        email: Unique email address.
        password_hash: Werkzeug-hashed password (never stored in plain text).
        role: 'user' or 'admin' — controls access to admin panel.
        created_at: Account creation timestamp.
    """
    __tablename__ = 'users'

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False, index=True)
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(256), nullable=False)
    role = db.Column(db.String(20), nullable=False, default='user')
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)

    # Relationship — one user → many predictions
    predictions = db.relationship('Prediction', backref='user', lazy='dynamic',
                                  cascade='all, delete-orphan')

    def set_password(self, password):
        """Hash and store the password using PBKDF2-SHA256."""
        self.password_hash = generate_password_hash(
            password, method='pbkdf2:sha256', salt_length=16
        )

    def check_password(self, password):
        """Verify a plain-text password against the stored hash."""
        return check_password_hash(self.password_hash, password)

    @property
    def is_admin(self):
        """Check if the user has admin privileges."""
        return self.role == 'admin'

    @property
    def total_scans(self):
        """Return the total number of scans performed by this user."""
        return self.predictions.count()

    @property
    def phishing_count(self):
        """Return how many phishing emails this user has detected."""
        return self.predictions.filter_by(prediction_result='Phishing').count()

    @property
    def legitimate_count(self):
        """Return how many legitimate emails this user has scanned."""
        return self.predictions.filter_by(prediction_result='Legitimate').count()

    def __repr__(self):
        return f'<User {self.username}>'


class Prediction(db.Model):
    """
    Prediction model — stores each phishing detection scan result.

    Attributes:
        id: Primary key.
        user_id: Foreign key → users table.
        email_text: The full email body that was analysed.
        prediction_result: 'Phishing' or 'Legitimate'.
        probability_score: Confidence percentage (0–100).
        risk_level: 'Critical', 'High', 'Medium', 'Low', 'Safe'.
        indicators: Comma-separated list of suspicious indicators found.
        created_at: Timestamp of the prediction.
    """
    __tablename__ = 'predictions'

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    email_text = db.Column(db.Text, nullable=False)
    prediction_result = db.Column(db.String(20), nullable=False)
    probability_score = db.Column(db.Float, nullable=False)
    risk_level = db.Column(db.String(20), nullable=False, default='Medium')
    indicators = db.Column(db.Text, nullable=True)  # Comma-separated indicators
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)

    @property
    def email_preview(self):
        """Return a short preview of the email text (first 120 characters)."""
        if len(self.email_text) > 120:
            return self.email_text[:120] + '…'
        return self.email_text

    @property
    def indicator_list(self):
        """Return the indicators as a Python list."""
        if self.indicators:
            return [i.strip() for i in self.indicators.split(',') if i.strip()]
        return []

    @property
    def risk_color(self):
        """Return the CSS colour class for the risk level."""
        mapping = {
            'Critical': 'danger',
            'High': 'warning',
            'Medium': 'info',
            'Low': 'success',
            'Safe': 'success',
        }
        return mapping.get(self.risk_level, 'info')

    def __repr__(self):
        return f'<Prediction {self.id} — {self.prediction_result}>'
