"""
Explainability module - shows which words contributed to the prediction.
Uses TF-IDF coefficients from the logistic regression model.
"""

import numpy as np
import joblib
import os


def get_model():
    """Load the trained ML pipeline."""
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                        'ml_model', 'phishing_model.pkl')
    if os.path.exists(path):
        return joblib.load(path)
    return None


def explain_prediction(email_text, model=None):
    """
    Extract the top TF-IDF features that contributed most to the
    classification decision for a given email.

    Uses the Logistic Regression coefficients combined with the
    TF-IDF feature values to determine which words pushed the
    prediction toward phishing or legitimate.

    Returns:
        dict with keys:
            - top_phishing_words: list of (word, score) driving phishing
            - top_legitimate_words: list of (word, score) driving legitimate
            - explanation: human-readable reasoning string
    """
    if model is None:
        model = get_model()
    if model is None:
        return {'top_phishing_words': [], 'top_legitimate_words': [],
                'explanation': 'Model not loaded.'}

    tfidf = model.named_steps['tfidf']
    classifier = model.named_steps['classifier']
    feature_names = np.array(tfidf.get_feature_names_out())
    coefficients = classifier.coef_[0]

    # Transform the email text
    tfidf_vector = tfidf.transform([email_text])
    feature_values = tfidf_vector.toarray()[0]

    # Multiply TF-IDF values by coefficients to get contribution scores
    contributions = feature_values * coefficients

    # Get non-zero contributions
    nonzero = np.nonzero(contributions)[0]
    if len(nonzero) == 0:
        return {'top_phishing_words': [], 'top_legitimate_words': [],
                'explanation': 'No significant features found.'}

    # Sort by contribution (positive = phishing, negative = legitimate)
    word_scores = [(feature_names[i], float(contributions[i])) for i in nonzero]
    word_scores.sort(key=lambda x: abs(x[1]), reverse=True)

    top_phishing = [(w, round(s, 4)) for w, s in word_scores if s > 0][:8]
    top_legitimate = [(w, round(abs(s), 4)) for w, s in word_scores if s < 0][:5]

    # Build explanation
    prediction = model.predict([email_text])[0]
    prob = model.predict_proba([email_text])[0]

    if prediction == 1:
        conf = round(prob[1] * 100, 1)
        if top_phishing:
            words = ', '.join([f'"{w}"' for w, _ in top_phishing[:4]])
            explanation = (
                f"The model classified this email as PHISHING with {conf}% confidence. "
                f"Key contributing features include {words}. "
                f"These terms are strongly associated with phishing patterns "
                f"in the training corpus based on TF-IDF weighted coefficients."
            )
        else:
            explanation = f"Classified as PHISHING ({conf}% confidence) based on overall text pattern."
    else:
        conf = round(prob[0] * 100, 1)
        explanation = (
            f"The model classified this email as LEGITIMATE with {conf}% confidence. "
            f"The text lacks typical phishing indicators and contains language "
            f"patterns consistent with genuine communications."
        )

    return {
        'top_phishing_words': top_phishing,
        'top_legitimate_words': top_legitimate,
        'explanation': explanation,
    }


def get_recommendation(prediction_result, risk_level, indicators):
    """
    Generate a contextual safety recommendation based on the analysis.

    Args:
        prediction_result: 'Phishing' or 'Legitimate'
        risk_level: 'Critical', 'High', 'Medium', 'Low', 'Safe'
        indicators: list of indicator dicts

    Returns:
        dict with 'title', 'message', 'actions' (list of strings)
    """
    if prediction_result == 'Phishing':
        if risk_level == 'Critical':
            return {
                'title': 'CRITICAL THREAT - Immediate Action Required',
                'message': (
                    'This email exhibits multiple high-confidence phishing indicators. '
                    'Do NOT click any links, download attachments, or reply with personal information.'
                ),
                'actions': [
                    'Delete this email immediately',
                    'Report to your IT security team',
                    'If you clicked any links, change your passwords now',
                    'Enable two-factor authentication on affected accounts',
                    'Monitor your accounts for unauthorized activity',
                ]
            }
        elif risk_level == 'High':
            return {
                'title': 'HIGH RISK - Exercise Extreme Caution',
                'message': (
                    'This email shows strong signs of a phishing attempt. '
                    'Verify the sender through an independent channel before taking any action.'
                ),
                'actions': [
                    'Do not click any links in the email',
                    'Verify the sender identity independently',
                    'Report the email as phishing',
                    'Check the actual sender email address carefully',
                ]
            }
        else:
            return {
                'title': 'SUSPICIOUS - Proceed With Caution',
                'message': (
                    'This email contains some suspicious elements. '
                    'While not definitively phishing, exercise caution.'
                ),
                'actions': [
                    'Verify the sender before responding',
                    'Hover over links to check URLs before clicking',
                    'Do not provide sensitive information',
                ]
            }
    else:
        if risk_level == 'Safe':
            return {
                'title': 'SAFE - No Threats Detected',
                'message': 'This email appears to be legitimate with no phishing indicators detected.',
                'actions': ['No immediate action required', 'Always stay vigilant with email communications']
            }
        else:
            return {
                'title': 'LIKELY SAFE - Minor Concerns',
                'message': 'This email appears legitimate but contains some common phrases that occasionally appear in phishing emails.',
                'actions': ['Verify sender if uncertain', 'Check links before clicking']
            }


def get_attack_category(indicators):
    """
    Classify the type of phishing attack based on detected indicators.

    Returns:
        dict with 'category', 'description', 'icon'
    """
    categories = {cat for ind in indicators for cat in [ind.get('category', '')]}

    if 'Credential Harvesting' in categories:
        return {
            'category': 'Credential Harvesting',
            'description': 'Attempts to steal login credentials, passwords, or personal data',
            'icon': 'bi-key-fill'
        }
    elif 'Financial' in categories:
        return {
            'category': 'Financial Fraud',
            'description': 'Attempts to steal money through fake invoices, prizes, or refunds',
            'icon': 'bi-currency-dollar'
        }
    elif 'Impersonation' in categories:
        return {
            'category': 'Brand Impersonation',
            'description': 'Impersonates a trusted brand or organization to gain trust',
            'icon': 'bi-person-badge'
        }
    elif 'Suspicious Links' in categories:
        return {
            'category': 'Malicious Link Distribution',
            'description': 'Contains suspicious or obfuscated URLs designed to redirect victims',
            'icon': 'bi-link-45deg'
        }
    elif 'Urgency' in categories:
        return {
            'category': 'Social Engineering',
            'description': 'Uses urgency and fear tactics to pressure victims into acting quickly',
            'icon': 'bi-exclamation-triangle-fill'
        }
    elif 'Technical' in categories:
        return {
            'category': 'Technical Exploit',
            'description': 'Attempts to deliver malware or exploit technical vulnerabilities',
            'icon': 'bi-bug-fill'
        }
    else:
        return {
            'category': 'General Phishing',
            'description': 'Generic phishing attempt with mixed indicators',
            'icon': 'bi-shield-exclamation'
        }
