"""
PhishGuard - Main Flask application
Handles all routes, authentication, email detection, and dashboard.
"""

import os
import io
import csv
import json
from datetime import datetime, timedelta
from functools import wraps
from collections import Counter

from flask import (
    Flask, render_template, redirect, url_for,
    flash, request, abort, jsonify, make_response
)
from flask_login import (
    LoginManager, login_user, logout_user,
    login_required, current_user
)
from flask_wtf.csrf import CSRFProtect

import joblib

from config import Config
from models import db, User, Prediction
from forms import RegistrationForm, LoginForm, DetectionForm
from utils.indicators import detect_indicators, get_risk_level, highlight_suspicious_words
from utils.explainability import explain_prediction, get_recommendation, get_attack_category


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# Application Factory
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

def create_app():
    """
    Create, configure, and return the Flask application instance.
    Uses the application factory pattern for testability.
    """
    app = Flask(__name__)
    app.config.from_object(Config)

    # Ensure database directory exists
    db_dir = os.path.join(os.path.dirname(__file__), 'database')
    os.makedirs(db_dir, exist_ok=True)

    # â”€â”€ Initialise Extensions â”€â”€
    db.init_app(app)
    csrf = CSRFProtect(app)
    login_manager = LoginManager(app)
    login_manager.login_view = 'login'
    login_manager.login_message = 'Please log in to access this page.'
    login_manager.login_message_category = 'info'

    # â”€â”€ Load ML Model â”€â”€
    model_path = os.path.join(os.path.dirname(__file__), 'ml_model', 'phishing_model.pkl')
    ml_model = None
    if os.path.exists(model_path):
        ml_model = joblib.load(model_path)
        print(f"[PhishGuard] âœ“ ML model loaded from {model_path}")
    else:
        print(f"[PhishGuard] âš  ML model not found at {model_path}")
        print("[PhishGuard]   Run 'python ml_model/train_model.py' to train the model first.")

    # â”€â”€ User Loader â”€â”€
    @login_manager.user_loader
    def load_user(user_id):
        """Load user by ID for Flask-Login session management."""
        return User.query.get(int(user_id))

    # â”€â”€ Admin Decorator â”€â”€
    def admin_required(f):
        """Restrict route access to admin users only."""
        @wraps(f)
        def decorated_function(*args, **kwargs):
            if not current_user.is_authenticated or not current_user.is_admin:
                abort(403)
            return f(*args, **kwargs)
        return decorated_function

    # â”€â”€ Context Processor â”€â”€
    @app.context_processor
    def inject_globals():
        """Inject global template variables."""
        return {
            'app_name': 'PhishGuard',
            'current_year': datetime.utcnow().year,
        }

    # â”€â”€ Jinja2 Custom Filters â”€â”€
    @app.template_filter('timeago')
    def timeago_filter(dt):
        """Convert a datetime to a human-readable relative time string."""
        if not dt:
            return ''
        now = datetime.utcnow()
        diff = now - dt
        seconds = diff.total_seconds()
        if seconds < 60:
            return 'just now'
        elif seconds < 3600:
            mins = int(seconds // 60)
            return f'{mins}m ago'
        elif seconds < 86400:
            hours = int(seconds // 3600)
            return f'{hours}h ago'
        elif seconds < 604800:
            days = int(seconds // 86400)
            return f'{days}d ago'
        else:
            return dt.strftime('%d %b %Y')


    @app.route('/')
    def index():
        """Landing page â€” hero section, features, and tech stack."""
        return render_template('index.html')

    @app.route('/about')
    def about():
        """About page â€” project information and model details."""
        return render_template('about.html')


    @app.route('/register', methods=['GET', 'POST'])
    def register():
        """User registration with input validation and duplicate checks."""
        if current_user.is_authenticated:
            return redirect(url_for('dashboard'))

        form = RegistrationForm()
        if form.validate_on_submit():
            user = User(
                username=form.username.data.strip(),
                email=form.email.data.strip().lower()
            )
            user.set_password(form.password.data)
            db.session.add(user)
            db.session.commit()
            flash('Registration successful! Please log in.', 'success')
            return redirect(url_for('login'))

        return render_template('register.html', form=form)

    @app.route('/login', methods=['GET', 'POST'])
    def login():
        """User login with session management."""
        if current_user.is_authenticated:
            return redirect(url_for('dashboard'))

        form = LoginForm()
        if form.validate_on_submit():
            user = User.query.filter_by(username=form.username.data.strip()).first()
            if user and user.check_password(form.password.data):
                login_user(user)
                flash(f'Welcome back, {user.username}!', 'success')
                next_page = request.args.get('next')
                return redirect(next_page or url_for('dashboard'))
            else:
                flash('Invalid username or password.', 'danger')

        return render_template('login.html', form=form)

    @app.route('/logout')
    @login_required
    def logout():
        """Log out the current user and redirect to landing page."""
        logout_user()
        flash('You have been logged out.', 'info')
        return redirect(url_for('index'))


    @app.route('/detect', methods=['GET', 'POST'])
    @login_required
    def detect():
        """
        Phishing email detection page.
        Accepts email text, runs ML prediction, identifies suspicious
        indicators, calculates risk level, and stores the result.
        """
        form = DetectionForm()
        result = None

        if form.validate_on_submit():
            email_text = form.email_text.data.strip()

            if ml_model is None:
                flash('ML model is not loaded. Please contact the administrator.', 'danger')
                return render_template('detect.html', form=form, result=None)

            # â”€â”€ ML Prediction â”€â”€
            prediction = ml_model.predict([email_text])[0]
            probability = ml_model.predict_proba([email_text])[0]

            if prediction == 1:
                prediction_result = 'Phishing'
                probability_score = round(probability[1] * 100, 2)
            else:
                prediction_result = 'Legitimate'
                probability_score = round(probability[0] * 100, 2)

            # â”€â”€ Suspicious Indicators â”€â”€
            indicators = detect_indicators(email_text)
            indicator_labels = [ind['label'] for ind in indicators]
            indicators_str = ', '.join(indicator_labels) if indicator_labels else ''

            # â”€â”€ Risk Level â”€â”€
            risk_level = get_risk_level(probability_score, prediction_result)

            # â”€â”€ Highlighted Text â”€â”€
            highlighted_text = highlight_suspicious_words(email_text)

            # -- AI Explainability (XAI) --
            explainability = explain_prediction(email_text, ml_model)
            attack_category = get_attack_category(indicators)
            recommendation = get_recommendation(prediction_result, risk_level, indicators)

            # â”€â”€ Save to Database â”€â”€
            pred_record = Prediction(
                user_id=current_user.id,
                email_text=email_text,
                prediction_result=prediction_result,
                probability_score=probability_score,
                risk_level=risk_level,
                indicators=indicators_str
            )
            db.session.add(pred_record)
            db.session.commit()

            # Redirect to dedicated results page
            return redirect(url_for('prediction_detail', pred_id=pred_record.id))

        return render_template('detect.html', form=form, result=None)


    @app.route('/dashboard')
    @login_required
    def dashboard():
        """
        Enhanced dashboard with analytics, timeline data,
        top indicators, and Chart.js visualisations.
        """
        predictions = Prediction.query.filter_by(user_id=current_user.id) \
            .order_by(Prediction.created_at.desc()).all()

        total = len(predictions)
        phishing = sum(1 for p in predictions if p.prediction_result == 'Phishing')
        legitimate = total - phishing
        avg_confidence = round(
            sum(p.probability_score for p in predictions) / total, 1
        ) if total > 0 else 0

        # Risk distribution for charts
        risk_counts = {'Critical': 0, 'High': 0, 'Medium': 0, 'Low': 0, 'Safe': 0}
        for p in predictions:
            if p.risk_level in risk_counts:
                risk_counts[p.risk_level] += 1

        # Confidence timeline (last 20 scans, chronological)
        timeline_preds = list(reversed(predictions[:20]))
        timeline_labels = [p.created_at.strftime('%d %b %H:%M') for p in timeline_preds]
        timeline_scores = [p.probability_score for p in timeline_preds]
        timeline_colors = ['#ff3d71' if p.prediction_result == 'Phishing' else '#00e676'
                           for p in timeline_preds]

        # Top indicators across all user predictions
        all_indicators = []
        for p in predictions:
            if p.indicators:
                all_indicators.extend([i.strip() for i in p.indicators.split(',') if i.strip()])
        top_indicators = Counter(all_indicators).most_common(8)

        # Phishing rate
        phishing_rate = round(phishing / total * 100, 1) if total > 0 else 0

        return render_template(
            'dashboard.html',
            predictions=predictions,
            total=total,
            phishing=phishing,
            legitimate=legitimate,
            avg_confidence=avg_confidence,
            risk_counts=json.dumps(risk_counts),
            chart_phishing=phishing,
            chart_legitimate=legitimate,
            timeline_labels=json.dumps(timeline_labels),
            timeline_scores=json.dumps(timeline_scores),
            timeline_colors=json.dumps(timeline_colors),
            top_indicators=top_indicators,
            phishing_rate=phishing_rate,
        )


    @app.route('/history')
    @login_required
    def history():
        """Full prediction history with search, filter, and risk filtering."""
        page = request.args.get('page', 1, type=int)
        search = request.args.get('search', '', type=str).strip()
        filter_type = request.args.get('filter', 'all', type=str)
        risk_filter = request.args.get('risk', 'all', type=str)

        query = Prediction.query.filter_by(user_id=current_user.id)

        if search:
            query = query.filter(Prediction.email_text.ilike(f'%{search}%'))
        if filter_type == 'phishing':
            query = query.filter_by(prediction_result='Phishing')
        elif filter_type == 'legitimate':
            query = query.filter_by(prediction_result='Legitimate')
        if risk_filter != 'all':
            query = query.filter_by(risk_level=risk_filter)

        predictions = query.order_by(Prediction.created_at.desc()) \
            .paginate(page=page, per_page=15, error_out=False)

        return render_template(
            'history.html',
            predictions=predictions,
            search=search,
            filter_type=filter_type,
            risk_filter=risk_filter,
        )

    @app.route('/history/export-csv')
    @login_required
    def export_csv():
        """Export the user's prediction history as a CSV file."""
        predictions = Prediction.query.filter_by(user_id=current_user.id) \
            .order_by(Prediction.created_at.desc()).all()

        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(['ID', 'Date', 'Result', 'Confidence', 'Risk Level',
                         'Indicators', 'Email Preview'])
        for p in predictions:
            writer.writerow([
                p.id,
                p.created_at.strftime('%Y-%m-%d %H:%M:%S'),
                p.prediction_result,
                f'{p.probability_score}%',
                p.risk_level,
                p.indicators or '',
                p.email_text[:200]
            ])

        response = make_response(output.getvalue())
        response.headers['Content-Type'] = 'text/csv; charset=utf-8'
        response.headers['Content-Disposition'] = \
            f'attachment; filename=phishguard_history_{current_user.username}.csv'
        return response


    @app.route('/prediction/<int:pred_id>')
    @login_required
    def prediction_detail(pred_id):
        """View full details of a single prediction."""
        pred = Prediction.query.get_or_404(pred_id)
        # Ensure users can only view their own predictions (admin can view all)
        if pred.user_id != current_user.id and not current_user.is_admin:
            abort(403)


        highlighted_text = highlight_suspicious_words(pred.email_text)
        indicators = detect_indicators(pred.email_text)

        # XAI data for the results page
        explainability = explain_prediction(pred.email_text, ml_model)
        attack_category = get_attack_category(indicators)
        recommendation = get_recommendation(pred.prediction_result, pred.risk_level, indicators)

        return render_template(
            'prediction_detail.html',
            pred=pred,
            highlighted_text=highlighted_text,
            indicators=indicators,
            explainability=explainability,
            attack_category=attack_category,
            recommendation=recommendation,
        )


    @app.route('/report/<int:pred_id>')
    @login_required
    def download_report(pred_id):
        """Generate and download a plain-text scan report."""
        pred = Prediction.query.get_or_404(pred_id)
        if pred.user_id != current_user.id and not current_user.is_admin:
            abort(403)

        indicators = detect_indicators(pred.email_text)

        report = f"""
â•”â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•—
â•‘                  PHISHGUARD â€” SCAN REPORT                       â•‘
â•šâ•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

  Report ID:       #{pred.id}
  Date:            {pred.created_at.strftime('%Y-%m-%d %H:%M:%S UTC')}
  User:            {pred.user.username}

â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

  PREDICTION:      {pred.prediction_result.upper()}
  CONFIDENCE:      {pred.probability_score}%
  RISK LEVEL:      {pred.risk_level}

â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

  SUSPICIOUS INDICATORS ({len(indicators)} found):
"""
        if indicators:
            for i, ind in enumerate(indicators, 1):
                report += f"    {i}. [{ind['category']}] {ind['label']}\n"
        else:
            report += "    None detected.\n"

        report += f"""
â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

  ANALYZED EMAIL TEXT:
  â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
  {pred.email_text}

â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
  Generated by PhishGuard â€” AI-Powered Phishing Detection System
  This report is for informational purposes only.
â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
"""
        response = make_response(report)
        response.headers['Content-Type'] = 'text/plain; charset=utf-8'
        response.headers['Content-Disposition'] = \
            f'attachment; filename=phishguard_report_{pred.id}.txt'
        return response


    @app.route('/admin')
    @login_required
    @admin_required
    def admin_panel():
        """Enhanced admin dashboard with analytics, top indicators, attack categories."""
        total_users = User.query.count()
        total_predictions = Prediction.query.count()
        phishing_count = Prediction.query.filter_by(prediction_result='Phishing').count()
        legitimate_count = Prediction.query.filter_by(prediction_result='Legitimate').count()

        risk_data = {
            'Critical': Prediction.query.filter_by(risk_level='Critical').count(),
            'High': Prediction.query.filter_by(risk_level='High').count(),
            'Medium': Prediction.query.filter_by(risk_level='Medium').count(),
            'Low': Prediction.query.filter_by(risk_level='Low').count(),
            'Safe': Prediction.query.filter_by(risk_level='Safe').count(),
        }

        recent_users = User.query.order_by(User.created_at.desc()).limit(10).all()
        recent_predictions = Prediction.query.order_by(
            Prediction.created_at.desc()
        ).limit(20).all()

        detection_rate = round(
            (phishing_count / total_predictions * 100), 1
        ) if total_predictions > 0 else 0

        # Top indicators across ALL predictions
        all_indicators = []
        all_preds = Prediction.query.all()
        for p in all_preds:
            if p.indicators:
                all_indicators.extend([i.strip() for i in p.indicators.split(',') if i.strip()])
        top_indicators = Counter(all_indicators).most_common(10)

        # Attack category breakdown from phishing predictions
        phishing_preds = Prediction.query.filter_by(prediction_result='Phishing').all()
        attack_cats = []
        for p in phishing_preds:
            inds = detect_indicators(p.email_text)
            cat = get_attack_category(inds)
            attack_cats.append(cat['category'])
        attack_breakdown = dict(Counter(attack_cats).most_common(6))

        # Scan activity timeline (last 7 days)
        activity_data = {}
        for i in range(6, -1, -1):
            day = datetime.utcnow().date() - timedelta(days=i)
            day_label = day.strftime('%d %b')
            count = Prediction.query.filter(
                db.func.date(Prediction.created_at) == day
            ).count()
            activity_data[day_label] = count

        # Average confidence
        avg_confidence = 0
        if total_predictions > 0:
            avg_confidence = round(
                sum(p.probability_score for p in all_preds) / total_predictions, 1
            )

        return render_template(
            'admin.html',
            total_users=total_users,
            total_predictions=total_predictions,
            phishing_count=phishing_count,
            legitimate_count=legitimate_count,
            detection_rate=detection_rate,
            risk_data=json.dumps(risk_data),
            recent_users=recent_users,
            recent_predictions=recent_predictions,
            top_indicators=top_indicators,
            attack_breakdown=json.dumps(attack_breakdown),
            activity_data=json.dumps(activity_data),
            avg_confidence=avg_confidence,
        )

    @app.route('/admin/users')
    @login_required
    @admin_required
    def admin_users():
        """Admin view â€” list all users with their statistics."""
        users = User.query.order_by(User.created_at.desc()).all()
        return render_template('admin_users.html', users=users)

    @app.route('/admin/toggle-role/<int:user_id>', methods=['POST'])
    @login_required
    @admin_required
    def toggle_user_role(user_id):
        """Toggle a user's role between 'user' and 'admin'."""
        user = User.query.get_or_404(user_id)
        if user.id == current_user.id:
            flash('You cannot change your own role.', 'warning')
        else:
            user.role = 'user' if user.role == 'admin' else 'admin'
            db.session.commit()
            flash(f"User '{user.username}' role changed to {user.role}.", 'success')
        return redirect(url_for('admin_users'))


    @app.route('/api/stats')
    @login_required
    def api_stats():
        """JSON API â€” return the current user's statistics."""
        total = current_user.total_scans
        phishing = current_user.phishing_count
        legitimate = current_user.legitimate_count
        return jsonify({
            'total': total,
            'phishing': phishing,
            'legitimate': legitimate,
            'phishing_rate': round(phishing / total * 100, 1) if total > 0 else 0,
        })


    @app.route('/testing')
    @login_required
    def testing():
        """Testing page with sample emails and model evaluation info."""
        sample_phishing = [
            "Urgent: Your account has been compromised! Click here immediately to verify your identity and reset your password before it's too late.",
            "Congratulations! You have won a $1,000,000 lottery prize. Click this link to claim your reward now before it expires.",
            "Your PayPal account has been limited. Please update your information within 24 hours or your account will be permanently suspended.",
            "ALERT: Your Netflix subscription payment failed. Update your billing information now to avoid service interruption.",
            "You have a pending refund of $500.00 from the IRS. Click here to submit your bank details and claim your tax refund today.",
        ]
        sample_legitimate = [
            "Hi team, please find attached the meeting notes from today's project review. Let me know if you have any questions.",
            "Dear Professor Smith, I wanted to follow up on the research proposal I submitted last week. Could we schedule a meeting to discuss it?",
            "Hello, this is a reminder that your dentist appointment is scheduled for Thursday at 2:00 PM. Please arrive 15 minutes early.",
            "Hi everyone, I'd like to invite you to our team building event this Saturday at Central Park. Lunch will be provided.",
            "Dear applicant, thank you for applying for the Software Engineer position. We'd like to invite you for an interview next Monday.",
        ]
        return render_template(
            'testing.html',
            sample_phishing=sample_phishing,
            sample_legitimate=sample_legitimate,
        )

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    # Error Handlers
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

    @app.errorhandler(403)
    def forbidden(e):
        return render_template(
            'error.html', error_code=403,
            error_message='Access Denied â€” You do not have permission to view this page.'
        ), 403

    @app.errorhandler(404)
    def not_found(e):
        return render_template(
            'error.html', error_code=404,
            error_message='Page Not Found â€” The page you are looking for does not exist.'
        ), 404

    @app.errorhandler(500)
    def server_error(e):
        return render_template(
            'error.html', error_code=500,
            error_message='Internal Server Error â€” Something went wrong on our end.'
        ), 500

    return app


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# Entry Point
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

if __name__ == '__main__':
    app = create_app()
    with app.app_context():
        db.create_all()
    app.run(debug=True, port=5000)

