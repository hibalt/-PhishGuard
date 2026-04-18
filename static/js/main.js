/**
 * PhishGuard — Main JavaScript
 * Handles navbar scroll, auto-dismiss flash messages, and animations.
 */

document.addEventListener('DOMContentLoaded', function() {

    // ── Navbar scroll effect ──
    const navbar = document.getElementById('main-nav');
    if (navbar) {
        window.addEventListener('scroll', function() {
            if (window.scrollY > 50) {
                navbar.style.background = 'rgba(10,14,26,0.95)';
                navbar.style.boxShadow = '0 4px 20px rgba(0,0,0,.4)';
            } else {
                navbar.style.background = 'rgba(17,24,39,0.88)';
                navbar.style.boxShadow = 'none';
            }
        });
    }

    // ── Auto-dismiss flash messages after 5 seconds ──
    document.querySelectorAll('.pg-alert').forEach(function(alert) {
        setTimeout(function() {
            if (alert && alert.parentElement) {
                alert.style.transition = 'opacity 0.5s, transform 0.5s';
                alert.style.opacity = '0';
                alert.style.transform = 'translateY(-10px)';
                setTimeout(function() { alert.remove(); }, 500);
            }
        }, 5000);
    });

    // ── Animate stat numbers on scroll ──
    const observer = new IntersectionObserver(function(entries) {
        entries.forEach(function(entry) {
            if (entry.isIntersecting) {
                entry.target.classList.add('pg-visible');
            }
        });
    }, { threshold: 0.1 });

    document.querySelectorAll('.pg-stat-card, .pg-feature-card, .pg-capability-card').forEach(function(el) {
        observer.observe(el);
    });
});
