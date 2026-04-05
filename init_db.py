"""
PhishGuard â€” Database Initialisation Script
Creates all tables and seeds an admin user account.

Usage:
    python init_db.py
"""

from app import create_app
from models import db, User


def init_db():
    """Initialise the database â€” create tables and seed admin user."""
    app = create_app()

    with app.app_context():
        # Create all tables
        db.create_all()
        print("[PhishGuard] âœ“ Database tables created.")

        # Seed admin user if it doesn't exist
        admin = User.query.filter_by(username='admin').first()
        if not admin:
            admin = User(
                username='admin',
                email='admin@phishguard.com',
                role='admin'
            )
            admin.set_password('admin123')
            db.session.add(admin)
            db.session.commit()
            print("[PhishGuard] âœ“ Admin user created.")
            print("             Username: admin")
            print("             Password: admin123")
        else:
            print("[PhishGuard] â„¹ Admin user already exists.")

        # Seed a demo regular user
        demo = User.query.filter_by(username='demo').first()
        if not demo:
            demo = User(
                username='demo',
                email='demo@phishguard.com',
                role='user'
            )
            demo.set_password('demo123')
            db.session.add(demo)
            db.session.commit()
            print("[PhishGuard] âœ“ Demo user created.")
            print("             Username: demo")
            print("             Password: demo123")
        else:
            print("[PhishGuard] â„¹ Demo user already exists.")

        print("\n[PhishGuard] Database initialisation complete!")


if __name__ == '__main__':
    init_db()

