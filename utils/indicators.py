"""
Scans email text for common phishing patterns using regex.
Returns a list of detected indicators.
"""

import re

# ──────────────────────────────────────────────
# Indicator Rule Definitions
# Each rule is a tuple: (pattern, indicator_label, category)
# ──────────────────────────────────────────────

INDICATOR_RULES = [
    # ── Urgency & Pressure Tactics ──
    (r'\b(urgent|immediately|right\s+now|act\s+now|asap)\b',
     'Urgent language detected', 'Urgency'),
    (r'\b(expire[sd]?|expir(ing|ation)|deadline|limited\s+time)\b',
     'Expiration/deadline pressure', 'Urgency'),
    (r'\b(suspend(ed)?|deactivat(ed?|e|ion)|terminat(ed?|e|ion)|frozen|locked)\b',
     'Account suspension threats', 'Urgency'),
    (r'\b(final\s+warning|last\s+chance|immediate\s+action)\b',
     'Final warning pressure', 'Urgency'),
    (r'\b(within\s+\d+\s+(hour|minute|day)s?|24\s*hours?|48\s*hours?)\b',
     'Time-limited deadline', 'Urgency'),

    # ── Credential Harvesting ──
    (r'\b(verify\s+(your\s+)?(identity|account|credentials|information))\b',
     'Identity verification request', 'Credential Harvesting'),
    (r'\b(confirm\s+(your\s+)?(password|login|details|identity))\b',
     'Credential confirmation request', 'Credential Harvesting'),
    (r'\b(reset\s+(your\s+)?password|change\s+(your\s+)?password)\b',
     'Password reset request', 'Credential Harvesting'),
    (r'\b(enter\s+(your\s+)?(password|credentials|login|ssn|social\s+security))\b',
     'Sensitive data request', 'Credential Harvesting'),
    (r'\b(update\s+(your\s+)?(billing|payment|bank|card)\s+(info|information|details))\b',
     'Financial information request', 'Credential Harvesting'),
    (r'\b(re-?enter|re-?confirm|re-?verify)\b',
     'Re-authentication request', 'Credential Harvesting'),

    # ── Suspicious Links & Domains ──
    (r'https?://[^\s]+\.(xyz|tk|ml|ga|cf|gq|top|buzz|club|info)\b',
     'Link to suspicious TLD domain', 'Suspicious Links'),
    (r'https?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}',
     'IP address link (not domain name)', 'Suspicious Links'),
    (r'\b(click\s+(here|below|this|the\s+link)|follow\s+this\s+link)\b',
     '"Click here" directive', 'Suspicious Links'),
    (r'\b(secure\s+link|secure\s+portal|secure\s+page|safe\s+link)\b',
     'Claims of "secure" link', 'Suspicious Links'),
    (r'bit\.ly|tinyurl|t\.co|goo\.gl|ow\.ly|is\.gd|buff\.ly',
     'Shortened URL detected', 'Suspicious Links'),

    # ── Financial Deception ──
    (r'\$\s*[\d,]+(\.\d{2})?',
     'Monetary amount mentioned', 'Financial'),
    (r'\b(refund|reimburs(e|ement)|claim\s+(your|the)\s+(prize|reward|money))\b',
     'Refund or prize claim', 'Financial'),
    (r'\b(lottery|prize|winner|won|congratulations|reward)\b',
     'Prize/lottery language', 'Financial'),
    (r'\b(wire\s+transfer|bank\s+details|routing\s+number|account\s+number)\b',
     'Banking details request', 'Financial'),
    (r'\b(free\s+(gift|iphone|ipad|card|offer|trial))\b',
     'Free gift offer', 'Financial'),
    (r'\b(invoice|payment\s+due|outstanding\s+(balance|payment))\b',
     'Invoice or payment demand', 'Financial'),

    # ── Impersonation & Spoofing ──
    (r'\b(dear\s+(valued\s+)?(customer|user|account\s+holder|member|client))\b',
     'Generic greeting (impersonation sign)', 'Impersonation'),
    (r'\b(paypal|netflix|amazon|apple|microsoft|google|wells\s+fargo|chase|irs|hmrc)\b',
     'Major brand name mentioned', 'Impersonation'),
    (r'\b(helpdesk|support\s+team|security\s+team|fraud\s+department)\b',
     'Claims to be from support team', 'Impersonation'),

    # ── Technical Red Flags ──
    (r'\b(attachment|download|open\s+the\s+(file|document|attachment))\b',
     'Prompts to open attachment', 'Technical'),
    (r'\b(malware|virus|infected|compromised|hacked|breach)\b',
     'Security scare language', 'Technical'),
    (r'\b(unauthorized|unusual\s+activity|suspicious\s+(activity|login|sign.in))\b',
     'Unusual activity warning', 'Technical'),
    (r'\b(docusign|e-?sign|digital\s+signature)\b',
     'Document signing request', 'Technical'),
]


def detect_indicators(email_text):
    """
    Scan email text for phishing indicators.

    Args:
        email_text (str): The raw email body text.

    Returns:
        list[dict]: A list of indicator dicts with keys:
            - 'label': Human-readable description
            - 'category': Indicator category
    """
    found = []
    seen_labels = set()
    text_lower = email_text.lower()

    for pattern, label, category in INDICATOR_RULES:
        if re.search(pattern, text_lower, re.IGNORECASE):
            if label not in seen_labels:
                found.append({'label': label, 'category': category})
                seen_labels.add(label)

    return found


def get_risk_level(probability_score, prediction_result):
    """
    Determine risk level based on the prediction and confidence.

    Args:
        probability_score (float): Confidence percentage (0–100).
        prediction_result (str): 'Phishing' or 'Legitimate'.

    Returns:
        str: Risk level — 'Critical', 'High', 'Medium', 'Low', or 'Safe'.
    """
    if prediction_result == 'Phishing':
        if probability_score >= 90:
            return 'Critical'
        elif probability_score >= 75:
            return 'High'
        elif probability_score >= 60:
            return 'Medium'
        else:
            return 'Low'
    else:
        if probability_score >= 85:
            return 'Safe'
        elif probability_score >= 70:
            return 'Low'
        else:
            return 'Medium'


def highlight_suspicious_words(email_text):
    """
    Return the email text with suspicious words/phrases wrapped in
    <mark> tags for visual highlighting in the UI.

    Args:
        email_text (str): Raw email body text.

    Returns:
        str: HTML string with suspicious phrases highlighted.
    """
    import html
    safe_text = html.escape(email_text)

    # Words/phrases to highlight
    highlight_patterns = [
        r'\b(urgent(ly)?|immediately|right\s+now|act\s+now)\b',
        r'\b(verify|confirm|update|reset)\s+(your\s+)?(password|account|identity|credentials|information)\b',
        r'\b(click\s+here|click\s+below|follow\s+this\s+link)\b',
        r'\b(suspend(ed)?|deactivat(ed)?|terminat(ed)?|frozen|locked|compromised)\b',
        r'\b(expire[sd]?|deadline|limited\s+time|final\s+warning)\b',
        r'\b(congratulations|winner|prize|lottery|reward|free\s+gift)\b',
        r'\b(wire\s+transfer|bank\s+details|credit\s+card|social\s+security)\b',
        r'\$\s*[\d,]+(\.\d{2})?',
    ]

    for pattern in highlight_patterns:
        safe_text = re.sub(
            pattern,
            r'<mark class="highlight-suspicious">\g<0></mark>',
            safe_text,
            flags=re.IGNORECASE
        )

    return safe_text
