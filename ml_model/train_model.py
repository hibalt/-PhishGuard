"""
Training script for the phishing classifier.
Trains TF-IDF + Logistic Regression and generates evaluation charts.
"""

import os
import sys
import joblib
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server-side rendering
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_curve, auc
)

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Output Directories
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), 'static', 'images')
os.makedirs(STATIC_DIR, exist_ok=True)

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Synthetic Phishing Email Dataset
# In production, load from CSV / database / API.
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

phishing_emails = [
    # â”€â”€ Urgency / Account Threats â”€â”€
    "Urgent: Your account has been compromised! Click here immediately to verify your identity and reset your password before it's too late.",
    "ALERT: Your Netflix subscription payment failed. Update your billing information now to avoid service interruption.",
    "Dear user, your Apple ID was used to sign in on a new device. If this wasn't you, click here to secure your account immediately.",
    "Your PayPal account has been limited. Please update your information within 24 hours or your account will be permanently suspended.",
    "FINAL WARNING: Your Microsoft Office 365 subscription will expire today. Renew immediately to avoid losing all your files and data.",
    "Security Alert: Someone tried to access your Gmail account. Verify your identity now by clicking the secure link below.",
    "Your Amazon order #38291 has been placed using your account. If you did not authorize this, click here to cancel and secure your account.",
    "Dear customer, your Wells Fargo account shows suspicious transactions. Log in through this secure link to review and confirm your recent activity.",
    "Verify your identity: We noticed a login attempt from an unrecognized device. Click below to confirm it was you or secure your account.",
    "Your bank account will be frozen within 48 hours unless you verify your identity. Click the secure link below to complete verification.",
    "Warning: Your computer has been infected with malware. Download our security tool immediately by clicking here to protect your data.",
    "Your WhatsApp account will be deactivated unless you verify your phone number. Click here to verify and keep your account active.",
    "Security notice: Multiple failed login attempts detected on your account. Reset your password now by clicking the link below.",
    "URGENT: Your domain name is about to expire. Renew it immediately by clicking here to prevent someone else from registering it.",
    "Dear account holder, we are updating our security protocols. Please re-enter your login credentials through this secure portal.",

    # â”€â”€ Prize / Lottery Scams â”€â”€
    "Congratulations! You have won a $1,000,000 lottery prize. Click this link to claim your reward now before it expires.",
    "Dear user, you have been selected for a special reward program. Claim your free iPhone 15 Pro by filling out this short survey now.",
    "Congratulations! Your email has been randomly selected to receive a $500 Walmart gift card. Click here to claim your prize now.",
    "Exclusive offer: Get 90% off on luxury watches. Limited time only! Click now to browse our collection and place your order.",
    "You've received a wire transfer of $15,000. Click here to accept the transfer and provide your banking details for deposit.",

    # â”€â”€ Financial / Tax Scams â”€â”€
    "You have a pending refund of $500.00 from the IRS. Click here to submit your bank details and claim your tax refund today.",
    "Dear valued customer, we detected unusual activity on your bank account. Please verify your credentials immediately by clicking below.",
    "Action required: Your credit card ending in 4832 was charged $999.99. If unauthorized, click here to dispute and get an immediate refund.",
    "You have an outstanding invoice of $2,340.00. Please click the attachment below to view the invoice and process payment immediately.",
    "Dear valued member, your loyalty points are about to expire. Redeem them now before they reset at the end of this month.",

    # â”€â”€ Delivery / Document Scams â”€â”€
    "Your DHL package could not be delivered. Click here to update your shipping address and schedule a new delivery attempt.",
    "Important: Your email storage is full. Click here to upgrade your mailbox and prevent losing incoming messages starting today.",
    "You received a secure document via DocuSign. Click here to review and sign the document before the deadline expires tomorrow.",
    "Your Dropbox shared folder has new files. Click here to view and download them before they are automatically deleted in 3 days.",
    "Urgent action required: Your social security number has been compromised. Call this number immediately or click here to protect your identity.",

    # â”€â”€ Additional Phishing Samples for Better Training â”€â”€
    "Dear client, your Chase online banking profile needs updating. Failure to act within 12 hours will result in account closure. Click here now.",
    "NOTICE: Unauthorized access detected on your iCloud account from Moscow, Russia. Secure your account immediately via this link.",
    "Your tax return has been flagged for review by HMRC. Submit your verification documents through the secure form below within 48 hours.",
    "Hello, we are writing to inform you that your Coinbase account may have been accessed by an unauthorized party. Please verify immediately.",
    "IT Department Notice: Your corporate email password will expire in 2 hours. Click here to update your credentials and maintain access.",
    "Attention: Your health insurance benefits are expiring. Update your personal and payment information by clicking below to avoid coverage loss.",
    "Your Spotify Premium subscription has been cancelled due to payment issues. Reactivate now by updating your billing details at the link below.",
    "Federal Express: A package addressed to you is being held at customs. Click here to pay the $4.99 processing fee and release your shipment.",
    "Your Google Drive storage is 95% full. Upgrade immediately or your oldest files will be permanently deleted. Click here for 50GB free upgrade.",
    "ALERT: Your Venmo account has been temporarily restricted due to suspicious activity. Verify your identity now to restore full access.",
]

legitimate_emails = [
    # â”€â”€ Work / Professional â”€â”€
    "Hi team, please find attached the meeting notes from today's project review. Let me know if you have any questions or feedback.",
    "Hi John, I've reviewed the quarterly report and it looks great overall. I have a few minor suggestions â€” see my comments in the attached document.",
    "Good morning team, just a reminder about our weekly standup meeting at 9:30 AM today. Please prepare your status updates in advance.",
    "Hi Mark, thanks for sending over the project timeline. I've reviewed it and everything looks on track. Let me know if you need any resources.",
    "Dear colleague, I'm sharing the updated project documentation with you. Please review sections 3 and 4 before our next sync meeting.",
    "Hi Alex, could you send me the latest version of the presentation slides? I need to review them before the client meeting on Wednesday.",
    "Hi team, please welcome our new colleague Maria who joins the marketing department today. Let's make her feel welcome and at home here!",
    "Hi David, I'm writing to confirm our meeting with the client at 3 PM tomorrow. I'll prepare the financial overview and share it beforehand.",
    "Hi everyone, the Q3 performance reviews have been completed and finalized. Please schedule a one-on-one with your manager to discuss your results.",
    "Hi team, the new software update will be deployed this weekend. Please save your work and log out of all systems by Friday at 5 PM.",

    # â”€â”€ Academic / School â”€â”€
    "Dear Professor Smith, I wanted to follow up on the research proposal I submitted last week. Could we schedule a meeting to discuss it?",
    "Dear parent, this is a reminder that parent-teacher conferences are next Thursday from 4-7 PM. Please sign up for a time slot online.",
    "Dear student, your library books are due on March 15th. Please return them on time to avoid any late charges on your account.",
    "Dear applicant, thank you for applying for the Software Engineer position. We'd like to invite you for an interview next Monday at 10 AM.",

    # â”€â”€ Personal â”€â”€
    "Hey Sarah, are we still on for lunch tomorrow at noon? I was thinking we could try that new Italian restaurant downtown.",
    "Hi Lisa, hope you're doing well! I wanted to share some photos from the conference last week. It was great catching up with you.",
    "Hey everyone, the company picnic has been rescheduled to next Saturday due to weather. Same location, same time â€” hope to see you there!",
    "Hi everyone, I'd like to invite you to our team building event this Saturday at Central Park. Lunch will be provided for all attendees.",

    # â”€â”€ Services & Appointments â”€â”€
    "Hello, this is a reminder that your dentist appointment is scheduled for Thursday at 2:00 PM. Please arrive 15 minutes early.",
    "Dear employees, please note that the office will be closed on Monday for the public holiday. Regular hours resume on Tuesday.",
    "Hello, your order #7823 has been shipped and is expected to arrive by Friday. You can track your package using the tracking number in your order confirmation.",
    "Dear customer, your service appointment has been confirmed for Tuesday at 10 AM. Our technician will arrive at the address you provided.",
    "Hello, thank you for your recent purchase at our store. Your receipt is attached for your records. We hope you enjoy your new items!",
    "Hello, we appreciate your feedback on our recent customer survey. Your responses help us improve our products and overall service quality.",
    "Dear member, your monthly gym membership fee has been processed successfully. Thank you for being a valued member of our fitness center.",
    "Dear tenant, this is a reminder that rent for March is due on the 1st. Please ensure timely payment through the online tenant portal.",
    "Hello, your annual subscription to Science Weekly has been renewed. You will continue to receive monthly issues at your registered email.",
    "Hello, this is a courtesy reminder that your car insurance policy renews next month. Please review your coverage and contact us with questions.",
    "Dear Dr. Johnson, attached are the lab results from last Tuesday's blood work. Everything looks normal â€” no further action is required.",
    "Dear neighbor, we're organizing a community clean-up event this Saturday morning. Volunteers are welcome â€” please bring gloves and bags.",

    # â”€â”€ Additional Legitimate Samples â”€â”€
    "Hi Team, I've uploaded the final version of the design mockups to the shared drive. Please review before our Friday design critique session.",
    "Hello, thank you for subscribing to our monthly newsletter. You'll receive industry insights and tips every first Monday of the month.",
    "Dear resident, water maintenance will be conducted in your building on Tuesday from 10 AM to 2 PM. We apologize for any inconvenience.",
    "Hi everyone, our quarterly town hall meeting is scheduled for next Wednesday at 3 PM in Conference Room B. All employees are encouraged to attend.",
    "Dear customer, your warranty for Product #8834 has been successfully registered. Your coverage is valid until December 2027.",
    "Hello, I'm reaching out to share the agenda for tomorrow's board meeting. Please review the attached PDF and let me know of any additions.",
    "Hi, just wanted to confirm our dinner reservation at La Trattoria for Saturday at 7:30 PM, party of six. See you there!",
    "Dear volunteer, thank you for signing up for the charity run next month. Your participant number is 2847. We'll send more details closer to the date.",
    "Good afternoon, the final exam schedule has been posted on the university portal. Please check your assigned time slots and rooms.",
    "Hi, I noticed you left your umbrella at the office today. I've kept it safe at the front desk â€” you can pick it up tomorrow morning.",
]

# Build dataset
texts = phishing_emails + legitimate_emails
labels = [1] * len(phishing_emails) + [0] * len(legitimate_emails)


def plot_confusion_matrix(y_true, y_pred, output_path):
    """Generate and save a styled confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    sns.set_style("dark")
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=['Legitimate', 'Phishing'],
        yticklabels=['Legitimate', 'Phishing'],
        cbar_kws={'label': 'Count'},
        annot_kws={'size': 28, 'weight': 'bold'},
        linewidths=2, linecolor='#1a1f35'
    )
    plt.xlabel('Predicted Label', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=16, fontweight='bold')
    plt.title('Confusion Matrix - Logistic Regression', fontsize=18, fontweight='bold', pad=15)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight',
                facecolor='#0f1423', edgecolor='none')
    plt.close()
    print(f"  [OK] Confusion matrix saved -> {output_path}")


def plot_model_comparison(lr_scores, rf_scores, output_path):
    """Generate a bar chart comparing Logistic Regression vs Random Forest."""
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14, 8))
    fig.patch.set_facecolor('#0f1423')
    ax.set_facecolor('#0f1423')

    bars1 = ax.bar(x - width/2, lr_scores, width, label='Logistic Regression',
                   color='#00d4ff', edgecolor='#1a1f35', linewidth=1.5)
    bars2 = ax.bar(x + width/2, rf_scores, width, label='Random Forest',
                   color='#7c4dff', edgecolor='#1a1f35', linewidth=1.5)

    # Value labels on bars
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                f'{bar.get_height():.2f}', ha='center', va='bottom',
                fontsize=10, fontweight='bold', color='#e8eaf6')
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                f'{bar.get_height():.2f}', ha='center', va='bottom',
                fontsize=10, fontweight='bold', color='#e8eaf6')

    ax.set_ylabel('Score', fontsize=12, color='#9fa8c7')
    ax.set_title('Model Performance Comparison', fontsize=15,
                 fontweight='bold', color='#e8eaf6', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11, color='#9fa8c7')
    ax.set_ylim(0, 1.15)
    ax.tick_params(colors='#6b7394')
    ax.spines['bottom'].set_color('#2a3050')
    ax.spines['left'].set_color('#2a3050')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(fontsize=10, facecolor='#1a1f35', edgecolor='#2a3050',
              labelcolor='#e8eaf6')
    ax.grid(axis='y', alpha=0.15, color='#6b7394')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight',
                facecolor='#0f1423', edgecolor='none')
    plt.close()
    print(f"  [OK] Model comparison chart saved -> {output_path}")


def plot_roc_curve(y_test, y_prob_lr, y_prob_rf, output_path):
    """Generate ROC curve for both models."""
    fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
    auc_lr = auc(fpr_lr, tpr_lr)

    fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)
    auc_rf = auc(fpr_rf, tpr_rf)

    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor('#0f1423')
    ax.set_facecolor('#0f1423')

    ax.plot(fpr_lr, tpr_lr, color='#00d4ff', linewidth=2.5,
            label=f'Logistic Regression (AUC = {auc_lr:.3f})')
    ax.plot(fpr_rf, tpr_rf, color='#7c4dff', linewidth=2.5,
            label=f'Random Forest (AUC = {auc_rf:.3f})')
    ax.plot([0, 1], [0, 1], 'r--', alpha=0.4, linewidth=1, label='Random Baseline')

    ax.set_xlabel('False Positive Rate', fontsize=12, color='#9fa8c7')
    ax.set_ylabel('True Positive Rate', fontsize=12, color='#9fa8c7')
    ax.set_title('ROC Curve Comparison', fontsize=15,
                 fontweight='bold', color='#e8eaf6', pad=15)
    ax.tick_params(colors='#6b7394')
    ax.spines['bottom'].set_color('#2a3050')
    ax.spines['left'].set_color('#2a3050')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(fontsize=10, facecolor='#1a1f35', edgecolor='#2a3050',
              labelcolor='#e8eaf6', loc='lower right')
    ax.grid(alpha=0.15, color='#6b7394')

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight',
                facecolor='#0f1423', edgecolor='none')
    plt.close()
    print(f"  âœ“ ROC curve saved â†’ {output_path}")



def plot_feature_importance(pipeline, output_path, top_n=20):
    """Generate a chart showing the top TF-IDF features by Logistic Regression coefficient."""
    import numpy as np
    tfidf = pipeline.named_steps['tfidf']
    classifier = pipeline.named_steps['classifier']
    feature_names = np.array(tfidf.get_feature_names_out())
    coefficients = classifier.coef_[0]

    # Top phishing features (highest positive coefficients)
    top_phishing_idx = np.argsort(coefficients)[-top_n:]
    top_legit_idx = np.argsort(coefficients)[:top_n]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 10))
    fig.patch.set_facecolor('#0f1423')

    # Phishing features
    ax1.set_facecolor('#0f1423')
    y_pos = np.arange(top_n)
    ax1.barh(y_pos, coefficients[top_phishing_idx], color='#ff3d71', edgecolor='#1a1f35', linewidth=0.5)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(feature_names[top_phishing_idx], fontsize=12, color='#e8eaf6')
    ax1.set_title('Top Phishing Indicators', fontsize=16, fontweight='bold', color='#ff3d71', pad=10)
    ax1.set_xlabel('Coefficient Weight', fontsize=13, color='#9fa8c7')
    ax1.tick_params(colors='#6b7394', labelsize=11)
    ax1.spines['bottom'].set_color('#2a3050')
    ax1.spines['left'].set_color('#2a3050')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.grid(axis='x', alpha=0.15, color='#6b7394')

    # Legitimate features
    ax2.set_facecolor('#0f1423')
    ax2.barh(y_pos, np.abs(coefficients[top_legit_idx]), color='#00e676', edgecolor='#1a1f35', linewidth=0.5)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(feature_names[top_legit_idx], fontsize=12, color='#e8eaf6')
    ax2.set_title('Top Legitimate Indicators', fontsize=16, fontweight='bold', color='#00e676', pad=10)
    ax2.set_xlabel('Coefficient Weight (abs)', fontsize=13, color='#9fa8c7')
    ax2.tick_params(colors='#6b7394', labelsize=11)
    ax2.spines['bottom'].set_color('#2a3050')
    ax2.spines['left'].set_color('#2a3050')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.grid(axis='x', alpha=0.15, color='#6b7394')

    fig.suptitle('Feature Importance Analysis (TF-IDF + Logistic Regression)',
                 fontsize=18, fontweight='bold', color='#e8eaf6', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='#0f1423', edgecolor='none')
    plt.close()
    print(f"  [OK] Feature importance chart saved: {output_path}")


def main():
    """Train, evaluate, and save the phishing detection models."""
    print("=" * 65)
    print("  PhishGuard â€” ML Model Training Pipeline")
    print("=" * 65)
    print(f"\n  Dataset size: {len(texts)} samples")
    print(f"    Phishing:   {labels.count(1)}")
    print(f"    Legitimate: {labels.count(0)}")

    # â”€â”€ Train/Test Split â”€â”€
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    print(f"\n  Train set: {len(X_train)} | Test set: {len(X_test)}")

    # â”€â”€ TF-IDF Configuration â”€â”€
    tfidf = TfidfVectorizer(
        max_features=5000,
        stop_words='english',
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.95,
        sublinear_tf=True
    )

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    # Model 1: Logistic Regression (Primary)
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    print("\n" + "â”€" * 50)
    print("  Training Model 1: TF-IDF + Logistic Regression")
    print("â”€" * 50)

    lr_pipeline = Pipeline([
        ('tfidf', tfidf),
        ('classifier', LogisticRegression(
            max_iter=1000,
            random_state=42,
            C=50.0,
            solver='lbfgs'
        ))
    ])

    lr_pipeline.fit(X_train, y_train)
    y_pred_lr = lr_pipeline.predict(X_test)
    y_prob_lr = lr_pipeline.predict_proba(X_test)[:, 1]

    lr_accuracy = accuracy_score(y_test, y_pred_lr)
    lr_precision = precision_score(y_test, y_pred_lr, zero_division=0)
    lr_recall = recall_score(y_test, y_pred_lr, zero_division=0)
    lr_f1 = f1_score(y_test, y_pred_lr, zero_division=0)

    print(f"\n  Accuracy:  {lr_accuracy:.4f}")
    print(f"  Precision: {lr_precision:.4f}")
    print(f"  Recall:    {lr_recall:.4f}")
    print(f"  F1 Score:  {lr_f1:.4f}")
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred_lr,
                                target_names=['Legitimate', 'Phishing'],
                                digits=4))

    # Cross-validation
    cv_scores = cross_val_score(lr_pipeline, texts, labels, cv=5, scoring='f1')
    print(f"  5-Fold Cross-Validation F1: {cv_scores.mean():.4f} Â± {cv_scores.std():.4f}")

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    # Model 2: Random Forest (Comparison)
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    print("\n" + "â”€" * 50)
    print("  Training Model 2: TF-IDF + Random Forest")
    print("â”€" * 50)

    rf_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=5000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.95,
            sublinear_tf=True
        )),
        ('classifier', RandomForestClassifier(
            n_estimators=100,
            max_depth=None,
            random_state=42
        ))
    ])

    rf_pipeline.fit(X_train, y_train)
    y_pred_rf = rf_pipeline.predict(X_test)
    y_prob_rf = rf_pipeline.predict_proba(X_test)[:, 1]

    rf_accuracy = accuracy_score(y_test, y_pred_rf)
    rf_precision = precision_score(y_test, y_pred_rf, zero_division=0)
    rf_recall = recall_score(y_test, y_pred_rf, zero_division=0)
    rf_f1 = f1_score(y_test, y_pred_rf, zero_division=0)

    print(f"\n  Accuracy:  {rf_accuracy:.4f}")
    print(f"  Precision: {rf_precision:.4f}")
    print(f"  Recall:    {rf_recall:.4f}")
    print(f"  F1 Score:  {rf_f1:.4f}")
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred_rf,
                                target_names=['Legitimate', 'Phishing'],
                                digits=4))

    # â”€â”€ Generate Visualisations â”€â”€
    print("\n" + "â”€" * 50)
    print("  Generating Evaluation Visualisations")
    print("â”€" * 50)

    plot_confusion_matrix(
        y_test, y_pred_lr,
        os.path.join(STATIC_DIR, 'confusion_matrix.png')
    )

    lr_scores = [lr_accuracy, lr_precision, lr_recall, lr_f1]
    rf_scores = [rf_accuracy, rf_precision, rf_recall, rf_f1]
    plot_model_comparison(
        lr_scores, rf_scores,
        os.path.join(STATIC_DIR, 'model_comparison.png')
    )

    plot_roc_curve(
        y_test, y_prob_lr, y_prob_rf,
        os.path.join(STATIC_DIR, 'roc_curve.png')
    )

    plot_feature_importance(
        lr_pipeline,
        os.path.join(STATIC_DIR, 'feature_importance.png')
    )


    # â”€â”€ Save Primary Model â”€â”€
    print("\n" + "â”€" * 50)
    print("  Saving Primary Model (Logistic Regression)")
    print("â”€" * 50)

    model_path = os.path.join(SCRIPT_DIR, 'phishing_model.pkl')
    joblib.dump(lr_pipeline, model_path)
    print(f"  âœ“ Model saved â†’ {model_path}")

    # â”€â”€ Summary â”€â”€
    print("\n" + "=" * 65)
    print("  Training Complete!")
    print("=" * 65)
    print(f"\n  Primary model: Logistic Regression (F1 = {lr_f1:.4f})")
    print(f"  Comparison:    Random Forest (F1 = {rf_f1:.4f})")
    print(f"\n  Model file:       {model_path}")
    print(f"  Confusion matrix: {os.path.join(STATIC_DIR, 'confusion_matrix.png')}")
    print(f"  Comparison chart: {os.path.join(STATIC_DIR, 'model_comparison.png')}")
    print(f"  ROC curve:        {os.path.join(STATIC_DIR, 'roc_curve.png')}\n")


if __name__ == '__main__':
    main()
