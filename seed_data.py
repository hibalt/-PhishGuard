"""
PhishGuard -- Seed Data Script
Populates the database with realistic prediction records across
multiple users with varied timestamps, confidence scores, and
email types to make the dashboard and analytics look populated.
"""
import random
from datetime import datetime, timedelta
from app import create_app
from models import db, User, Prediction
from utils.indicators import detect_indicators, get_risk_level

# Realistic phishing email samples
PHISHING_EMAILS = [
    "URGENT: Your PayPal account has been limited due to suspicious activity. Verify your identity within 24 hours or your account will be permanently suspended. Click here to verify now.",
    "Dear customer, your Chase bank account shows an unauthorized transaction of $1,499.99. If you did not authorize this, click here immediately to dispute and secure your account.",
    "Congratulations! You have been selected to receive a $500 Amazon gift card. Claim your reward now by clicking the link below before it expires in 24 hours.",
    "ALERT: Your Netflix subscription payment failed. Update your billing information now at the link below to avoid losing access to your account.",
    "Security Notice: Someone attempted to sign in to your Microsoft 365 account from an unrecognized device in Moscow, Russia. Click here to secure your account immediately.",
    "Dear valued customer, your Wells Fargo online banking profile needs updating. Failure to verify within 12 hours will result in account suspension. Click the secure link below.",
    "You have a pending tax refund of $2,847.00 from the IRS. Submit your bank details through our secure portal to receive your refund within 3-5 business days.",
    "FINAL WARNING: Your Apple ID was used to make a purchase of $999.99. If this wasn't you, click here to cancel the transaction and secure your account.",
    "Your university email account will be deactivated unless you verify your credentials. Click here to re-authenticate and maintain access to all university services.",
    "IT Department: Your corporate email password expires in 2 hours. Click the link below to update your credentials immediately or lose access to company systems.",
    "IMPORTANT: Your Coinbase account may have been compromised. Verify your identity and enable enhanced security by clicking the secure verification link below.",
    "Dear account holder, we detected unusual login activity on your HSBC account. Please verify your credentials through this secure portal within 48 hours.",
    "Exclusive offer: Get 90% off luxury watches! Limited time only. Click now to browse and claim your VIP discount before stock runs out.",
    "Your DHL package #38291 could not be delivered. Click here to update your shipping address and pay the $4.99 redelivery fee to receive your package.",
    "Federal Express: A customs fee of $12.50 is required for your international shipment. Click here to pay and release your package for delivery.",
    "HR Department: Your direct deposit information needs updating. Click the secure link below to verify your bank account details for this month's payroll.",
    "Your Spotify Premium subscription has been cancelled due to payment failure. Reactivate now by updating your billing details at the link below.",
    "ALERT: Your Venmo account has been temporarily restricted due to suspicious activity. Verify your identity now to restore full access.",
    "Dear member, your health insurance benefits are expiring. Update your personal and payment information by clicking below to avoid coverage loss.",
    "Your Google Drive storage is 98% full. Click here for a free 100GB upgrade before your oldest files are permanently deleted.",
    "WARNING: Multiple failed login attempts detected on your Instagram account. Reset your password immediately through this secure link.",
    "Dear customer, your Amazon Prime membership payment was declined. Update your payment method within 24 hours or lose your Prime benefits.",
    "NOTICE: Your social security number may have been compromised in a recent data breach. Click here to check and protect your identity now.",
    "Your Zoom Pro subscription will expire today. Renew immediately by clicking below to avoid losing your meeting recordings and premium features.",
    "Congratulations! Your email was randomly selected to receive a $1,000 Walmart gift card. Click here to claim before this offer expires.",
]

LEGITIMATE_EMAILS = [
    "Hi team, please find attached the meeting notes from today's project review. Let me know if you have any questions about the action items.",
    "Dear Professor Williams, I wanted to follow up on the research proposal I submitted last week. Could we schedule a meeting to discuss the methodology?",
    "Hello, this is a reminder that your dentist appointment is scheduled for Thursday at 2:00 PM. Please arrive 15 minutes early for paperwork.",
    "Hi everyone, I'd like to invite you to our team building event this Saturday at Central Park. Lunch will be provided for all attendees.",
    "Dear applicant, thank you for applying for the Software Engineer position. We'd like to invite you for a technical interview next Monday at 10 AM.",
    "Good morning team, just a reminder about our weekly standup meeting at 9:30 AM today. Please prepare your status updates before the call.",
    "Hi Sarah, the quarterly financial report has been finalized and uploaded to the shared drive. Please review sections 3 and 4 before Friday.",
    "Dear customer, your order #78234 has been shipped via Royal Mail and is expected to arrive by Friday. Track your delivery using the link in your confirmation email.",
    "Hi Mark, thanks for sending over the project timeline. Everything looks on track for the Q3 launch. Let me know if you need additional resources.",
    "Dear tenant, this is a friendly reminder that rent for May is due on the 1st. Please ensure payment through the online tenant portal.",
    "Hello, your annual car insurance policy renewal is coming up next month. Please review your current coverage details and contact us with any questions.",
    "Hi team, the new office printer has been installed on the 3rd floor. The setup guide and driver downloads are available on the intranet.",
    "Dear student, your library books are due on March 15th. Please return them on time to avoid late charges on your student account.",
    "Hi everyone, the company holiday party is confirmed for December 15th at the Grand Hotel. RSVP by Friday if you plan to attend.",
    "Good afternoon, the final exam schedule has been posted on the university portal. Please check your assigned exam times and room numbers.",
    "Hi David, I've reviewed the contract amendments and everything looks good. I'll send the signed copy back to the legal team by end of day.",
    "Dear parent, this is a reminder that parent-teacher conferences are next Thursday from 4-7 PM. Please sign up for a time slot online.",
    "Hi Lisa, hope you're doing well! I wanted to share some photos from last week's conference. It was great catching up with everyone.",
    "Dear Dr. Johnson, attached are the lab results from Tuesday's blood work. Everything looks normal and no further action is required at this time.",
    "Hi team, we'll be conducting scheduled server maintenance this Sunday from 2-6 AM. Please save your work and expect brief service interruptions.",
    "Hello, thank you for subscribing to our monthly newsletter. You'll receive curated industry insights and tips every first Monday.",
    "Dear colleague, I'm sharing the updated project documentation. Please review the API specifications before our integration meeting on Wednesday.",
    "Hi, just confirming our lunch reservation at La Trattoria for Saturday at 12:30 PM, party of four. Looking forward to it!",
    "Dear volunteer, thank you for signing up for the charity marathon. Your participant number is #2847 and your start time is 8:00 AM.",
    "Hi everyone, the Q3 performance reviews have been completed. Please schedule a one-on-one with your manager to discuss your results.",
]


def seed_data():
    """Populate database with realistic prediction records."""
    app = create_app()

    with app.app_context():
        # Ensure users exist
        admin = User.query.filter_by(username='admin').first()
        demo = User.query.filter_by(username='demo').first()

        if not admin or not demo:
            print("[!] Run init_db.py first to create users.")
            return

        # Create additional test users
        extra_users = []
        for uname, email in [('sarah', 'sarah@example.com'), ('james', 'james@example.com')]:
            u = User.query.filter_by(username=uname).first()
            if not u:
                u = User(username=uname, email=email, role='user')
                u.set_password('password123')
                db.session.add(u)
                db.session.commit()
                print(f"  [OK] Created user: {uname}")
            extra_users.append(u)

        all_users = [demo, admin] + extra_users
        user_weights = [0.45, 0.15, 0.25, 0.15]  # demo gets most scans

        # Check existing count
        existing = Prediction.query.count()
        if existing >= 40:
            print(f"[i] Database already has {existing} predictions. Skipping seed.")
            return

        print(f"\n  Seeding predictions...")
        count = 0
        now = datetime.utcnow()

        # Generate 60 predictions spread over last 30 days
        for i in range(60):
            user = random.choices(all_users, weights=user_weights, k=1)[0]
            is_phishing = random.random() < 0.55  # 55% phishing rate

            if is_phishing:
                email_text = random.choice(PHISHING_EMAILS)
            else:
                email_text = random.choice(LEGITIMATE_EMAILS)

            # Use real model for prediction
            from utils.explainability import get_model
            model = get_model()
            if model:
                pred = model.predict([email_text])[0]
                prob = model.predict_proba([email_text])[0]
                if pred == 1:
                    prediction_result = 'Phishing'
                    probability_score = round(prob[1] * 100, 2)
                else:
                    prediction_result = 'Legitimate'
                    probability_score = round(prob[0] * 100, 2)
            else:
                prediction_result = 'Phishing' if is_phishing else 'Legitimate'
                probability_score = round(random.uniform(70, 99), 2)

            indicators = detect_indicators(email_text)
            indicator_labels = [ind['label'] for ind in indicators]
            indicators_str = ', '.join(indicator_labels)
            risk_level = get_risk_level(probability_score, prediction_result)

            # Random timestamp within last 30 days
            days_ago = random.uniform(0, 30)
            created_at = now - timedelta(days=days_ago)

            record = Prediction(
                user_id=user.id,
                email_text=email_text,
                prediction_result=prediction_result,
                probability_score=probability_score,
                risk_level=risk_level,
                indicators=indicators_str,
                created_at=created_at
            )
            db.session.add(record)
            count += 1

        db.session.commit()
        print(f"  [OK] Seeded {count} prediction records.")
        print(f"  Total predictions in database: {Prediction.query.count()}")
        print("\n  Seed complete!")


if __name__ == '__main__':
    seed_data()
