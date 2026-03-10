"""
PhishGuard — Configuration Module
Centralised configuration for the Flask application.
"""

import os

basedir = os.path.abspath(os.path.dirname(__file__))


class Config:
    """Application configuration — loaded from environment or defaults."""

    # Secret key for session signing & CSRF protection
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'phishguard-secret-key-change-in-production'

    # SQLite database path
    SQLALCHEMY_DATABASE_URI = os.environ.get('DATABASE_URL') or \
        'sqlite:///' + os.path.join(basedir, 'database', 'phishguard.db')
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # CSRF protection
    WTF_CSRF_ENABLED = True

    # Session security
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = 'Lax'
    PERMANENT_SESSION_LIFETIME = 3600  # 1 hour

    # Upload limits
    MAX_CONTENT_LENGTH = 2 * 1024 * 1024  # 2MB max request size
