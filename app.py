"""
AI Code Review Agent
Integrates GitHub/GitLab/Bitbucket webhooks, LangChain + GPT-4,
Semgrep SAST, OSV dependency scanning, code smell detection,
architecture review, compliance checking, and learning mode.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import random
import json
import hashlib
from datetime import datetime, timedelta
from typing import List, Dict, Any

# ============================================================
# CONFIGURATION & MOCK DATA
# ============================================================

st.set_page_config(
    page_title="AI Code Review Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
    }
    .severity-critical { color: #dc3545; font-weight: bold; }
    .severity-high { color: #fd7e14; font-weight: bold; }
    .severity-medium { color: #ffc107; font-weight: bold; }
    .severity-low { color: #28a745; font-weight: bold; }
    .patch-block {
        background: #1e1e1e;
        color: #d4d4d4;
        padding: 1rem;
        border-radius: 8px;
        font-family: 'Courier New', monospace;
        font-size: 0.85rem;
        overflow-x: auto;
    }
    .patch-add { color: #4ec9b0; }
    .patch-remove { color: #f48771; }
    .patch-meta { color: #569cd6; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# OWASP Top 10 & CWE MAPPING
# ============================================================

OWASP_CWE_MAP = {
    "A01:2021 - Broken Access Control": {
        "cwes": ["CWE-22", "CWE-35", "CWE-200", "CWE-264", "CWE-284", "CWE-285", "CWE-352", "CWE-377", "CWE-402", "CWE-425", "CWE-441", "CWE-522", "CWE-540", "CWE-639", "CWE-770", "CWE-862", "CWE-863"],
        "description": "Restrictions on what authenticated users are allowed to do are often not properly enforced."
    },
    "A02:2021 - Cryptographic Failures": {
        "cwes": ["CWE-259", "CWE-310", "CWE-312", "CWE-319", "CWE-321", "CWE-322", "CWE-323", "CWE-324", "CWE-325", "CWE-326", "CWE-327", "CWE-328", "CWE-330", "CWE-331"],
        "description": "Failures related to cryptography which lead to exposure of sensitive data."
    },
    "A03:2021 - Injection": {
        "cwes": ["CWE-79", "CWE-89", "CWE-564", "CWE-917", "CWE-78", "CWE-77", "CWE-113", "CWE-116", "CWE-652"],
        "description": "Application is vulnerable to injection attacks like SQL, NoSQL, OS command, LDAP, etc."
    },
    "A04:2021 - Insecure Design": {
        "cwes": ["CWE-209", "CWE-256", "CWE-501", "CWE-522", "CWE-640"],
        "description": "Missing or ineffective control design leading to security weaknesses."
    },
    "A05:2021 - Security Misconfiguration": {
        "cwes": ["CWE-2", "CWE-11", "CWE-13", "CWE-15", "CWE-16", "CWE-260", "CWE-315", "CWE-520", "CWE-526", "CWE-776"],
        "description": "Security misconfiguration can happen at any level of an application stack."
    },
    "A06:2021 - Vulnerable and Outdated Components": {
        "cwes": ["CWE-1104"],
        "description": "Using components with known vulnerabilities."
    },
    "A07:2021 - Identification and Authentication Failures": {
        "cwes": ["CWE-287", "CWE-384", "CWE-256", "CWE-302", "CWE-307", "CWE-613", "CWE-798"],
        "description": "Confirmation of the user's identity, authentication, and session management."
    },
    "A08:2021 - Software and Data Integrity Failures": {
        "cwes": ["CWE-345", "CWE-353", "CWE-426", "CWE-494", "CWE-502", "CWE-757", "CWE-829", "CWE-830"],
        "description": "Code and infrastructure that does not protect against integrity violations."
    },
    "A09:2021 - Security Logging and Monitoring Failures": {
        "cwes": ["CWE-117", "CWE-223", "CWE-532", "CWE-778"],
        "description": "Without logging and monitoring, breaches cannot be detected."
    },
    "A10:2021 - Server-Side Request Forgery": {
        "cwes": ["CWE-918"],
        "description": "SSRF flaws occur when a web application fetches a remote resource without validating the URL."
    },
}

# Compliance patterns
COMPLIANCE_PATTERNS = {
    "GDPR": {
        "patterns": [
            (r"password\s*=\s*['\"].*['\"]", "Hardcoded credentials (GDPR Art. 32)"),
            (r"SELECT\s+\*\s+FROM\s+users", "Potential unfiltered PII retrieval (GDPR Art. 5)"),
            (r"log\s*\(\s*.*password", "Logging sensitive data (GDPR Art. 32)"),
            (r"console\.log\s*\(.*token", "Exposing tokens in logs (GDPR Art. 32)"),
            (r"localStorage\.setItem\s*\(\s*['\"].*token", "Storing tokens in localStorage (GDPR Art. 32)"),
        ],
        "description": "General Data Protection Regulation - EU data privacy law"
    },
    "HIPAA": {
        "patterns": [
            (r"ssn|social_security", "PHI field handling (HIPAA §164.312)"),
            (r"medical_record|patient_id", "PHI access without encryption (HIPAA §164.312(a)(2)(iv))"),
            (r"SELECT.*FROM.*patients.*WHERE", "Unencrypted PHI query (HIPAA §164.312(e)(2)(ii))"),
            (r"print\s*\(.*diagnosis", "Logging PHI (HIPAA §164.312(b))"),
        ],
        "description": "Health Insurance Portability and Accountability Act"
    },
    "PCI-DSS": {
        "patterns": [
            (r"\b\d{13,16}\b", "Potential credit card number in code (PCI Req 3.4)"),
            (r"cvv|cvc", "CVV storage prohibited (PCI Req 3.2)"),
            (r"track1|track2|track_data", "Sensitive authentication data (PCI Req 3.2)"),
            (r"encrypt.*=.*false", "Encryption disabled for cardholder data (PCI Req 3.4)"),
        ],
        "description": "Payment Card Industry Data Security Standard"
    },
}


# ============================================================
# MOCK DATA GENERATORS
# ============================================================

def generate_mock_prs():
    """Generate mock Pull Requests for the queue."""
    repos = ["acme/frontend-app", "acme/payment-service", "acme/user-api", "acme/auth-module"]
    authors = ["alice", "bob", "carol", "dave", "eve", "frank"]
    statuses = ["pending", "in_review", "approved", "changes_requested"]
    prs = []
    for i in range(15):
        prs.append({
            "id": f"PR-{1000 + i}",
            "repo": random.choice(repos),
            "author": random.choice(authors),
            "title": random.choice([
                "feat: add user authentication flow",
                "fix: resolve payment processing timeout",
                "refactor: extract payment logic to service",
                "chore: upgrade dependencies",
                "feat: implement GDPR consent modal",
                "fix: SQL injection in search endpoint",
                "refactor: split monolith into services",
                "feat: add HIPAA audit logging",
                "fix: XSS vulnerability in comments",
                "chore: update CI/CD pipeline",
            ]),
            "status": random.choice(statuses),
            "changed_files": random.randint(2, 45),
            "additions": random.randint(50, 1500),
            "deletions": random.randint(10, 800),
            "created": (datetime.now() - timedelta(hours=random.randint(1, 72))).strftime("%Y-%m-%d %H:%M"),
            "severity": random.choice(["critical", "high", "medium", "low"]),
        })
    return prs


def generate_mock_vulnerabilities():
    """Generate mock vulnerability findings."""
    vulns = [
        {
            "id": "VULN-001",
            "type": "SAST",
            "rule": "sql_injection",
            "severity": "critical",
            "file": "src/api/users.py",
            "line": 42,
            "code": 'query = f"SELECT * FROM users WHERE id = {user_id}"',
            "owasp": "A03:2021 - Injection",
            "cwe": "CWE-89",
            "description": "SQL Injection via string interpolation",
        },
        {
            "id": "VULN-002",
            "type": "SAST",
            "rule": "hardcoded_secret",
            "severity": "high",
            "file": "src/config/settings.py",
            "line": 15,
            "code": 'API_KEY = "sk_live_abc123xyz"',
            "owasp": "A07:2021 - Identification and Authentication Failures",
            "cwe": "CWE-798",
            "description": "Hardcoded API key in source code",
        },
        {
            "id": "VULN-003",
            "type": "SAST",
            "rule": "xss_reflected",
            "severity": "high",
            "file": "src/views/comments.html",
            "line": 88,
            "code": "<div>{{ user_input | safe }}</div>",
            "owasp": "A03:2021 - Injection",
            "cwe": "CWE-79",
            "description": "Reflected XSS via unsafe template rendering",
        },
        {
            "id": "VULN-004",
            "type": "SAST",
            "rule": "path_traversal",
            "severity": "medium",
            "file": "src/utils/file_handler.py",
            "line": 23,
            "code": 'open(f"/uploads/{filename}")',
            "owasp": "A01:2021 - Broken Access Control",
            "cwe": "CWE-22",
            "description": "Path traversal vulnerability in file upload",
        },
        {
            "id": "VULN-005",
            "type": "SCA",
            "rule": "osv_vuln",
            "severity": "critical",
            "file": "package.json",
            "line": 0,
            "code": '"lodash": "^4.17.15"',
            "owasp": "A06:2021 - Vulnerable and Outdated Components",
            "cwe": "CWE-1104",
            "description": "lodash 4.17.15 has Prototype Pollution (GHSA-35jh-r3h4-6jhm)",
        },
        {
            "id": "VULN-006",
            "type": "SCA",
            "rule": "osv_vuln",
            "severity": "high",
            "file": "requirements.txt",
            "line": 0,
            "code": "Django==3.2.0",
            "owasp": "A06:2021 - Vulnerable and Outdated Components",
            "cwe": "CWE-1104",
            "description": "Django 3.2.0 has SQL injection in QuerySet.order_by() (CVE-2021-33203)",
        },
        {
            "id": "VULN-007",
            "type": "SAST",
            "rule": "weak_crypto",
            "severity": "medium",
            "file": "src/utils/crypto.py",
            "line": 12,
            "code": 'hashlib.md5(password.encode()).hexdigest()',
            "owasp": "A02:2021 - Cryptographic Failures",
            "cwe": "CWE-328",
            "description": "Use of weak MD5 hash for password storage",
        },
        {
            "id": "VULN-008",
            "type": "SAST",
            "rule": "insecure_deserialization",
            "severity": "critical",
            "file": "src/api/data.py",
            "line": 67,
            "code": "pickle.loads(user_data)",
            "owasp": "A08:2021 - Software and Data Integrity Failures",
            "cwe": "CWE-502",
            "description": "Insecure deserialization using pickle on untrusted data",
        },
    ]
    return vulns


def generate_code_smells():
    """Generate mock code smell findings."""
    return [
        {
            "type": "Dead Code",
            "severity": "low",
            "file": "src/utils/legacy.py",
            "line": 45,
            "code": "def deprecated_function():\n    pass  # Never called",
            "description": "Function 'deprecated_function' is never called in the codebase",
            "recommendation": "Remove unused function to reduce maintenance burden",
        },
        {
            "type": "Cyclomatic Complexity",
            "severity": "high",
            "file": "src/services/payment.py",
            "line": 120,
            "code": "def process_payment(...):  # Complexity: 47",
            "description": "Function has cyclomatic complexity of 47 (threshold: 10)",
            "recommendation": "Break down into smaller functions using Strategy pattern",
        },
        {
            "type": "Anti-Pattern: God Class",
            "severity": "high",
            "file": "src/models/user.py",
            "line": 1,
            "code": "class UserManager:  # 2,340 lines",
            "description": "Class has 2,340 lines and 47 methods - violates SRP",
            "recommendation": "Split into UserService, UserRepository, UserValidator",
        },
        {
            "type": "Anti-Pattern: Magic Numbers",
            "severity": "medium",
            "file": "src/utils/calculator.py",
            "line": 88,
            "code": "tax = subtotal * 0.0825 + shipping * 1.15",
            "description": "Magic numbers 0.0825 and 1.15 used without explanation",
            "recommendation": "Extract to named constants: TAX_RATE, SHIPPING_TAX_RATE",
        },
        {
            "type": "Code Duplication",
            "severity": "medium",
            "file": "src/api/orders.py",
            "line": 234,
            "code": "# Same validation logic appears in 5 files",
            "description": "Validation logic duplicated across 5 files (87% similarity)",
            "recommendation": "Extract to shared validator class or decorator",
        },
        {
            "type": "Long Method",
            "severity": "medium",
            "file": "src/controllers/report.py",
            "line": 15,
            "code": "def generate_report(...):  # 312 lines",
            "description": "Method has 312 lines (threshold: 50)",
            "recommendation": "Extract sub-responsibilities into helper methods",
        },
    ]


def generate_architecture_suggestions():
    """Generate mock architecture review suggestions."""
    return {
        "current_state": {
            "type": "Monolith",
            "modules": 1,
            "total_files": 847,
            "coupling_score": 0.78,
            "cohesion_score": 0.42,
        },
        "suggested_split": [
            {
                "service": "user-service",
                "files": ["src/models/user.py", "src/api/users.py", "src/auth/"],
                "responsibilities": ["User CRUD", "Authentication", "Profile management"],
                "rationale": "High cohesion in user-related code, low coupling with other domains",
            },
            {
                "service": "payment-service",
                "files": ["src/models/payment.py", "src/api/payments.py", "src/billing/"],
                "responsibilities": ["Payment processing", "Invoicing", "Refunds"],
                "rationale": "PCI-DSS compliance boundary; should be isolated for security",
            },
            {
                "service": "notification-service",
                "files": ["src/notifications/", "src/templates/email/"],
                "responsibilities": ["Email", "SMS", "Push notifications"],
                "rationale": "Independent scaling needs; async by nature",
            },
            {
                "service": "order-service",
                "files": ["src/models/order.py", "src/api/orders.py", "src/cart/"],
                "responsibilities": ["Order lifecycle", "Cart management", "Inventory checks"],
                "rationale": "Core business domain with distinct data model",
            },
            {
                "service": "analytics-service",
                "files": ["src/analytics/", "src/reports/"],
                "responsibilities": ["Business metrics", "Reporting", "Dashboards"],
                "rationale": "Read-heavy workload; can be optimized separately",
            },
        ],
        "migration_strategy": "Strangler Fig Pattern - gradually extract services starting with notification-service (lowest risk)",
        "estimated_effort": "12-16 weeks with a team of 4 engineers",
    }


def generate_compliance_findings():
    """Generate mock compliance findings."""
    findings = []
    for standard, data in COMPLIANCE_PATTERNS.items():
        for i, (pattern, desc) in enumerate(data["patterns"][:2]):
            findings.append({
                "standard": standard,
                "severity": "high" if standard == "HIPAA" else "medium",
                "file": f"src/{standard.lower()}/module_{i}.py",
                "line": random.randint(10, 200),
                "pattern": pattern,
                "description": desc,
                "remediation": f"Apply {standard} compliant pattern - see internal wiki",
            })
    return findings


def generate_leaderboard():
    """Generate mock team leaderboard."""
    return [
        {"rank": 1, "name": "Alice Chen", "reviews": 47, "issues_caught": 182, "quality_score": 96, "avg_response_time": "2.3h"},
        {"rank": 2, "name": "Bob Martinez", "reviews": 42, "issues_caught": 156, "quality_score": 94, "avg_response_time": "2.8h"},
        {"rank": 3, "name": "Carol Johnson", "reviews": 38, "issues_caught": 143, "quality_score": 92, "avg_response_time": "3.1h"},
        {"rank": 4, "name": "Dave Kim", "reviews": 35, "issues_caught": 128, "quality_score": 89, "avg_response_time": "3.5h"},
        {"rank": 5, "name": "Eve Thompson", "reviews": 31, "issues_caught": 112, "quality_score": 87, "avg_response_time": "4.0h"},
        {"rank": 6, "name": "Frank Wilson", "reviews": 28, "issues_caught": 98, "quality_score": 85, "avg_response_time": "4.2h"},
    ]


# ============================================================
# AI AGENT SIMULATION (LangChain + GPT-4 mock)
# ============================================================

class CodeReviewAgent:
    """Simulates LangChain agent with GPT-4 fine-tuned on secure coding."""

    def __init__(self):
        self.tools = ["semgrep_scanner", "osv_scanner", "code_smell_detector", "compliance_checker"]
        self.memory = []

    def review_code(self, code: str, context: str = "") -> Dict[str, Any]:
        """Simulate AI code review with structured output."""
        # Simulate thinking process
        thinking_steps = [
            "🔍 Parsing code structure and identifying entry points...",
            "🔐 Running Semgrep SAST rules (security, correctness, performance)...",
            "📦 Querying OSV database for vulnerable dependencies...",
            "🧠 Analyzing code patterns against secure coding best practices...",
            "📊 Computing cyclomatic complexity and code smells...",
            "✅ Cross-referencing findings with OWASP Top 10 and CWE...",
            "🎯 Generating fix suggestions as Git patches...",
        ]

        # Generate AI review
        review = {
            "summary": f"Found {random.randint(3, 12)} issues across {random.randint(2, 8)} files. "
                      f"Code quality score: {random.randint(55, 85)}/100. "
                      f"Recommendation: {'Request changes' if random.random() > 0.3 else 'Approve with comments'}.",
            "thinking": thinking_steps,
            "findings": generate_mock_vulnerabilities()[:random.randint(3, 6)],
            "code_smells": generate_code_smells()[:random.randint(2, 4)],
            "patches": self._generate_patches(),
        }
        return review

    def _generate_patches(self) -> List[Dict[str, str]]:
        """Generate Git patch suggestions."""
        return [
            {
                "file": "src/api/users.py",
                "patch": """@@ -40,7 +40,9 @@ def get_user(user_id):
-    query = f"SELECT * FROM users WHERE id = {user_id}"
-    result = db.execute(query)
+    query = "SELECT * FROM users WHERE id = :user_id"
+    result = db.execute(query, {"user_id": user_id})
     return result.fetchone()""",
                "explanation": "Use parameterized queries to prevent SQL injection",
            },
            {
                "file": "src/utils/crypto.py",
                "patch": """@@ -10,5 +10,6 @@ import hashlib
+import bcrypt

 def hash_password(password):
-    return hashlib.md5(password.encode()).hexdigest()
+    return bcrypt.hashpw(password.encode(), bcrypt.gensalt())""",
                "explanation": "Replace MD5 with bcrypt for secure password hashing",
            },
            {
                "file": "src/api/data.py",
                "patch": """@@ -65,6 +65,8 @@ def process_data(user_data):
-    data = pickle.loads(user_data)
+    import json
+    data = json.loads(user_data)
+    validate_schema(data)
     return transform(data)""",
                "explanation": "Replace pickle with JSON for safe deserialization",
            },
        ]

    def suggest_architecture(self, repo_structure: Dict) -> Dict:
        """Simulate architecture review."""
        return generate_architecture_suggestions()

    def check_compliance(self, code: str, standards: List[str]) -> List[Dict]:
        """Simulate compliance checking."""
        findings = []
        for standard in standards:
            if standard in COMPLIANCE_PATTERNS:
                findings.extend([
                    {
                        "standard": standard,
                        "severity": "high",
                        "file": f"src/{standard.lower()}/module.py",
                        "description": COMPLIANCE_PATTERNS[standard]["patterns"][0][1],
                    }
                ])
        return findings


# Initialize agent
agent = CodeReviewAgent()


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown("## 🤖 AI Code Review Agent")
st.sidebar.markdown("---")

# Platform selection
st.sidebar.markdown("### 🔗 Connected Platforms")
platforms = st.sidebar.multiselect(
    "Select platforms",
    ["GitHub", "GitLab", "Bitbucket"],
    default=["GitHub"],
)

# Mode selection
st.sidebar.markdown("---")
st.sidebar.markdown("### 📍 Navigation")
mode = st.sidebar.radio(
    "Select Mode",
    [
        "📊 Dashboard",
        "📝 PR Review Queue",
        "🔍 Code Review (AI Agent)",
        "🛡️ Vulnerability Scanner",
        "👃 Code Smell Detector",
        "🏗️ Architecture Review",
        "📜 Compliance Checker",
        "🎓 Learning Mode",
    ],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ Agent Configuration")
st.sidebar.selectbox("LLM Model", ["GPT-4 Turbo", "GPT-4", "GPT-4o"], index=0)
st.sidebar.slider("Review Strictness", 1, 10, 7)
st.sidebar.checkbox("Auto-generate patches", value=True)
st.sidebar.checkbox("Enable learning mode", value=True)

st.sidebar.markdown("---")
st.sidebar.info("🔑 No API key required - running in demo mode")


# ============================================================
# DASHBOARD MODE
# ============================================================

if mode == "📊 Dashboard":
    st.markdown('<p class="main-header">📊 Security & Quality Dashboard</p>', unsafe_allow_html=True)

    # Top metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Open PRs", "23", "+5 this week")
    with col2:
        st.metric("Critical Issues", "8", "-2 vs last week")
    with col3:
        st.metric("Avg Code Quality", "82/100", "+3 pts")
    with col4:
        st.metric("Vulnerabilities Fixed", "47", "92% fix rate")

    st.markdown("---")

    # Charts row
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("📈 Vulnerability Trends (Last 30 Days)")
        dates = pd.date_range(end=datetime.now(), periods=30)
        vuln_data = pd.DataFrame({
            "Date": dates,
            "Critical": np.random.poisson(2, 30).cumsum() * 0.3 + 5,
            "High": np.random.poisson(4, 30).cumsum() * 0.5 + 10,
            "Medium": np.random.poisson(6, 30).cumsum() * 0.7 + 15,
            "Low": np.random.poisson(8, 30).cumsum() * 0.9 + 20,
        })
        fig_trend = px.line(
            vuln_data.melt(id_vars="Date", var_name="Severity", value_name="Count"),
            x="Date", y="Count", color="Severity",
            color_discrete_map={"Critical": "#dc3545", "High": "#fd7e14", "Medium": "#ffc107", "Low": "#28a745"},
        )
        fig_trend.update_layout(height=350)
        st.plotly_chart(fig_trend, use_container_width=True)

    with col_right:
        st.subheader("🎯 OWASP Top 10 Distribution")
        owasp_counts = {k.split(" - ")[1]: random.randint(2, 20) for k in OWASP_CWE_MAP.keys()}
        fig_owasp = px.pie(
            names=list(owasp_counts.keys()),
            values=list(owasp_counts.values()),
            hole=0.4,
        )
        fig_owasp.update_layout(height=350)
        st.plotly_chart(fig_owasp, use_container_width=True)

    st.markdown("---")

    # Team leaderboard
    st.subheader("🏆 Team Leaderboard")
    leaderboard = pd.DataFrame(generate_leaderboard())
    st.dataframe(
        leaderboard,
        use_container_width=True,
        hide_index=True,
        column_config={
            "rank": st.column_config.NumberColumn("Rank", width="small"),
            "name": st.column_config.TextColumn("Team Member", width="medium"),
            "reviews": st.column_config.NumberColumn("Reviews", width="small"),
            "issues_caught": st.column_config.NumberColumn("Issues Caught", width="small"),
            "quality_score": st.column_config.ProgressColumn("Quality Score", min_value=0, max_value=100, width="small"),
            "avg_response_time": st.column_config.TextColumn("Avg Response", width="small"),
        },
    )

    st.markdown("---")

    # Code quality scores by repo
    st.subheader("📊 Code Quality Scores by Repository")
    repos_df = pd.DataFrame({
        "Repository": ["frontend-app", "payment-service", "user-api", "auth-module", "notification-svc"],
        "Quality Score": [88, 76, 91, 84, 79],
        "Security Score": [82, 94, 87, 90, 75],
        "Maintainability": [90, 72, 93, 81, 83],
    })
    fig_repos = px.bar(
        repos_df.melt(id_vars="Repository", var_name="Metric", value_name="Score"),
        x="Repository", y="Score", color="Metric",
        barmode="group",
        color_discrete_sequence=["#667eea", "#764ba2", "#f093fb"],
    )
    fig_repos.update_layout(height=350)
    st.plotly_chart(fig_repos, use_container_width=True)


# ============================================================
# PR REVIEW QUEUE MODE
# ============================================================

elif mode == "📝 PR Review Queue":
    st.markdown('<p class="main-header">📝 Pull Request Review Queue</p>', unsafe_allow_html=True)

    prs = generate_mock_prs()
    prs_df = pd.DataFrame(prs)

    # Filters
    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        filter_status = st.multiselect("Filter by status", ["pending", "in_review", "approved", "changes_requested"], default=["pending", "in_review"])
    with col_f2:
        filter_severity = st.multiselect("Filter by severity", ["critical", "high", "medium", "low"], default=["critical", "high", "medium", "low"])
    with col_f3:
        filter_repo = st.multiselect("Filter by repo", prs_df["repo"].unique().tolist())

    # Apply filters
    filtered = prs_df[
        prs_df["status"].isin(filter_status) &
        prs_df["severity"].isin(filter_severity) &
        (prs_df["repo"].isin(filter_repo) if filter_repo else True)
    ]

    st.info(f"📬 Showing {len(filtered)} PRs awaiting review")

    for _, pr in filtered.iterrows():
        with st.expander(f"**{pr['id']}** - {pr['title']}  |  {pr['repo']}  |  by {pr['author']}", expanded=False):
            col_a, col_b, col_c, col_d = st.columns(4)
            col_a.metric("Status", pr["status"].replace("_", " ").title())
            col_b.metric("Files Changed", pr["changed_files"])
            col_c.metric("Additions", f"+{pr['additions']}")
            col_d.metric("Deletions", f"-{pr['deletions']}")

            severity_class = f"severity-{pr['severity']}"
            st.markdown(f"**Highest Severity:** <span class='{severity_class}'>{pr['severity'].upper()}</span>", unsafe_allow_html=True)
            st.markdown(f"**Created:** {pr['created']}")

            col_btn1, col_btn2, col_btn3 = st.columns(3)
            with col_btn1:
                if st.button(f"🤖 AI Review - {pr['id']}", key=f"review_{pr['id']}"):
                    with st.spinner("AI agent analyzing..."):
                        import time
                        time.sleep(1.5)
                    st.success("✅ Review complete! See findings below.")
                    st.json(agent.review_code("", pr["title"]))
            with col_btn2:
                st.button(f"👁️ View Diff - {pr['id']}", key=f"diff_{pr['id']}")
            with col_btn3:
                st.button(f"✅ Approve - {pr['id']}", key=f"approve_{pr['id']}")


# ============================================================
# CODE REVIEW (AI AGENT) MODE
# ============================================================

elif mode == "🔍 Code Review (AI Agent)":
    st.markdown('<p class="main-header">🔍 AI Code Review</p>', unsafe_allow_html=True)
    st.markdown("**Powered by LangChain + GPT-4 fine-tuned on secure coding practices**")

    tab1, tab2, tab3 = st.tabs(["📝 Paste Code", "📁 From Repository", "🔗 Webhook Event"])

    with tab1:
        code_input = st.text_area(
            "Paste your code for review:",
            height=300,
            placeholder="# Paste your code here...\ndef process_user_input(user_id):\n    query = f\"SELECT * FROM users WHERE id = {user_id}\"\n    return db.execute(query)",
        )
        language = st.selectbox("Language", ["Python", "JavaScript", "TypeScript", "Java", "Go", "Rust"])

        if st.button("🚀 Run AI Review", type="primary"):
            if code_input:
                with st.status("🤖 AI Agent is reviewing your code...", expanded=True) as status:
                    review = agent.review_code(code_input)
                    for step in review["thinking"]:
                        st.write(step)
                        import time
                        time.sleep(0.3)
                    status.update(label="✅ Review complete!", state="complete", expanded=False)

                st.markdown("### 📋 Review Summary")
                st.success(review["summary"])

                st.markdown("### 🐛 Findings")
                for finding in review["findings"]:
                    severity_class = f"severity-{finding['severity']}"
                    with st.expander(f"<span class='{severity_class}'>[{finding['severity'].upper()}]</span> {finding['description']} - {finding['file']}:{finding['line']}", expanded=False):
                        st.markdown(f"**Rule:** `{finding['rule']}`")
                        st.markdown(f"**OWASP:** {finding['owasp']}")
                        st.markdown(f"**CWE:** {finding['cwe']}")
                        st.code(finding["code"], language=language.lower())

                st.markdown("### 🩹 Suggested Patches (Git format)")
                for patch in review["patches"]:
                    with st.expander(f"📄 {patch['file']}", expanded=True):
                        st.markdown(f"**Explanation:** {patch['explanation']}")
                        st.markdown(f'<div class="patch-block"><pre>{patch["patch"]}</pre></div>', unsafe_allow_html=True)
                        col_c1, col_c2 = st.columns([1, 4])
                        with col_c1:
                            st.button("✅ Apply Patch", key=f"apply_{patch['file']}")
            else:
                st.warning("Please paste some code to review.")

    with tab2:
        repo_url = st.text_input("Repository URL", placeholder="https://github.com/org/repo")
        branch = st.text_input("Branch", value="main")
        path = st.text_input("Path (optional)", placeholder="src/")
        if st.button("🔍 Review Repository"):
            st.info(f"🤖 Scanning {repo_url}@{branch}... (demo mode)")
            review = agent.review_code("")
            st.success(review["summary"])

    with tab3:
        st.markdown("### 🔗 Webhook Configuration")
        st.code("""# Example webhook payload (GitHub)
{
  "action": "opened",
  "pull_request": {
    "number": 42,
    "head": {"sha": "abc123", "ref": "feature/auth"},
    "base": {"ref": "main"},
    "user": {"login": "alice"}
  },
  "repository": {
    "full_name": "acme/frontend-app"
  }
}""", language="json")
        st.info("Configure webhook URL in your GitHub/GitLab/Bitbucket settings to receive PR events automatically.")


# ============================================================
# VULNERABILITY SCANNER MODE
# ============================================================

elif mode == "🛡️ Vulnerability Scanner":
    st.markdown('<p class="main-header">🛡️ Vulnerability Scanner</p>', unsafe_allow_html=True)
    st.markdown("**Semgrep SAST + OSV Dependency Scanning → OWASP Top 10 + CWE Mapping**")

    tab_sast, tab_sca, tab_all = st.tabs(["🔬 Semgrep SAST", "📦 OSV Dependencies", "📊 All Findings"])

    vulns = generate_mock_vulnerabilities()

    with tab_sast:
        sast_findings = [v for v in vulns if v["type"] == "SAST"]
        st.info(f"Found **{len(sast_findings)}** SAST issues")

        for f in sast_findings:
            severity_class = f"severity-{f['severity']}"
            with st.expander(f"<span class='{severity_class}'>[{f['severity'].upper()}]</span> {f['description']}", expanded=False):
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown(f"**File:** `{f['file']}:{f['line']}`")
                    st.markdown(f"**Rule:** `{f['rule']}`")
                with col2:
                    st.markdown(f"**OWASP:** {f['owasp']}")
                    st.markdown(f"**CWE:** {f['cwe']}")
                st.code(f["code"], language="python")

    with tab_sca:
        sca_findings = [v for v in vulns if v["type"] == "SCA"]
        st.info(f"Found **{len(sca_findings)}** vulnerable dependencies")

        for f in sca_findings:
            severity_class = f"severity-{f['severity']}"
            with st.expander(f"<span class='{severity_class}'>[{f['severity'].upper()}]</span> {f['description']}", expanded=False):
                st.markdown(f"**File:** `{f['file']}`")
                st.code(f["code"], language="json" if "json" in f["file"] else "text")
                st.markdown(f"**OWASP:** {f['owasp']}")
                st.markdown(f"**CWE:** {f['cwe']}")

    with tab_all:
        # OWASP distribution chart
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.subheader("OWASP Top 10 Distribution")
            owasp_counts = {}
            for v in vulns:
                owasp_counts[v["owasp"]] = owasp_counts.get(v["owasp"], 0) + 1
            fig_owasp = px.bar(
                x=list(owasp_counts.values()),
                y=list(owasp_counts.keys()),
                orientation="h",
                labels={"x": "Count", "y": "OWASP Category"},
            )
            fig_owasp.update_layout(height=400)
            st.plotly_chart(fig_owasp, use_container_width=True)

        with col_c2:
            st.subheader("Severity Breakdown")
            sev_counts = {}
            for v in vulns:
                sev_counts[v["severity"]] = sev_counts.get(v["severity"], 0) + 1
            fig_sev = px.pie(
                names=list(sev_counts.keys()),
                values=list(sev_counts.values()),
                color_discrete_map={"critical": "#dc3545", "high": "#fd7e14", "medium": "#ffc107", "low": "#28a745"},
            )
            fig_sev.update_layout(height=400)
            st.plotly_chart(fig_sev, use_container_width=True)

        st.dataframe(
            pd.DataFrame(vulns)[["id", "type", "severity", "file", "line", "description", "owasp", "cwe"]],
            use_container_width=True,
            hide_index=True,
        )


# ============================================================
# CODE SMELL DETECTOR MODE
# ============================================================

elif mode == "👃 Code Smell Detector":
    st.markdown('<p class="main-header">👃 Code Smell Detector</p>', unsafe_allow_html=True)
    st.markdown("**Detects dead code, cyclomatic complexity, and anti-patterns**")

    smells = generate_code_smells()

    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Dead Code Instances", sum(1 for s in smells if s["type"] == "Dead Code"))
    with col2:
        st.metric("High Complexity", sum(1 for s in smells if "Complexity" in s["type"]))
    with col3:
        st.metric("Anti-Patterns", sum(1 for s in smells if "Anti-Pattern" in s["type"]))
    with col4:
        st.metric("Total Smells", len(smells))

    st.markdown("---")

    # Type distribution
    col_left, col_right = st.columns([1, 2])
    with col_left:
        type_counts = {}
        for s in smells:
            type_counts[s["type"]] = type_counts.get(s["type"], 0) + 1
        fig_types = px.pie(names=list(type_counts.keys()), values=list(type_counts.values()), hole=0.4)
        fig_types.update_layout(height=300)
        st.plotly_chart(fig_types, use_container_width=True)

    with col_right:
        st.subheader("📋 All Code Smells")
        for smell in smells:
            severity_class = f"severity-{smell['severity']}"
            with st.expander(f"<span class='{severity_class}'>[{smell['severity'].upper()}]</span> {smell['type']} - {smell['file']}:{smell['line']}", expanded=False):
                st.markdown(f"**Issue:** {smell['description']}")
                st.code(smell["code"], language="python")
                st.success(f"**💡 Recommendation:** {smell['recommendation']}")


# ============================================================
# ARCHITECTURE REVIEW MODE
# ============================================================

elif mode == "🏗️ Architecture Review":
    st.markdown('<p class="main-header">🏗️ Architecture Review</p>', unsafe_allow_html=True)
    st.markdown("**Analyzes repo structure and suggests microservices split**")

    arch = generate_architecture_suggestions()

    # Current state
    st.subheader("📊 Current Architecture")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Type", arch["current_state"]["type"])
    with col2:
        st.metric("Total Files", arch["current_state"]["total_files"])
    with col3:
        st.metric("Coupling Score", f"{arch['current_state']['coupling_score']:.2f}", "High = Bad")
    with col4:
        st.metric("Cohesion Score", f"{arch['current_state']['cohesion_score']:.2f}", "Low = Bad")

    st.markdown("---")

    # Suggested microservices
    st.subheader("🎯 Suggested Microservices Split")
    services = arch["suggested_split"]

    for svc in services:
        with st.expander(f"📦 **{svc['service']}**", expanded=True):
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**Responsibilities:**")
                for r in svc["responsibilities"]:
                    st.markdown(f"- {r}")
                st.markdown("**Files to extract:**")
                for f in svc["files"]:
                    st.code(f, language="text")
            with col_b:
                st.info(f"**Rationale:** {svc['rationale']}")

    st.markdown("---")

    # Migration strategy
    st.subheader("🗺️ Migration Strategy")
    st.success(f"**Approach:** {arch['migration_strategy']}")
    st.info(f"**Estimated Effort:** {arch['estimated_effort']}")

    # Visualization
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[s["service"] for s in services],
        y=[len(s["files"]) for s in services],
        marker_color=["#667eea", "#764ba2", "#f093fb", "#4facfe", "#43e97b"],
    ))
    fig.update_layout(
        title="Files per Microservice",
        xaxis_title="Service",
        yaxis_title="Number of Files",
        height=350,
    )
    st.plotly_chart(fig, use_container_width=True)


# ============================================================
# COMPLIANCE CHECKER MODE
# ============================================================

elif mode == "📜 Compliance Checker":
    st.markdown('<p class="main-header">📜 Compliance Checker</p>', unsafe_allow_html=True)
    st.markdown("**GDPR · HIPAA · PCI-DSS Pattern Detection**")

    standards = st.multiselect(
        "Select compliance standards to check:",
        ["GDPR", "HIPAA", "PCI-DSS"],
        default=["GDPR", "HIPAA", "PCI-DSS"],
    )

    if st.button("🔍 Run Compliance Scan", type="primary"):
        findings = generate_compliance_findings()
        filtered_findings = [f for f in findings if f["standard"] in standards]

        st.info(f"Found **{len(filtered_findings)}** compliance issues across {len(standards)} standards")

        # Summary by standard
        col1, col2, col3 = st.columns(3)
        for i, std in enumerate(["GDPR", "HIPAA", "PCI-DSS"]):
            count = sum(1 for f in filtered_findings if f["standard"] == std)
            with [col1, col2, col3][i]:
                st.metric(f"{std} Issues", count)

        st.markdown("---")

        for finding in filtered_findings:
            severity_class = f"severity-{finding['severity']}"
            with st.expander(f"<span class='{severity_class}'>[{finding['standard']}]</span> {finding['description']}", expanded=False):
                st.markdown(f"**File:** `{finding['file']}:{finding['line']}`")
                st.markdown(f"**Pattern:** `{finding['pattern']}`")
                st.markdown(f"**Remediation:** {finding['remediation']}")
                st.info(COMPLIANCE_PATTERNS[finding["standard"]]["description"])

        # Compliance score
        total_possible = len(standards) * 100
        score = max(0, total_possible - len(filtered_findings) * 15)
        st.progress(score / total_possible)
        st.markdown(f"**Overall Compliance Score: {score}/{total_possible}**")


# ============================================================
# LEARNING MODE
# ============================================================

elif mode == "🎓 Learning Mode":
    st.markdown('<p class="main-header">🎓 Learning Mode</p>', unsafe_allow_html=True)
    st.markdown("**Adapts review style based on team feedback and past code history**")

    tab_feedback, tab_history, tab_settings = st.tabs(["💬 Feedback", "📚 Code History", "⚙️ Adaptation Settings"])

    with tab_feedback:
        st.subheader("Recent Feedback on AI Reviews")
        feedback_data = [
            {"pr": "PR-1042", "finding": "SQL Injection", "team_response": "Agreed - Fixed", "impact": "positive"},
            {"pr": "PR-1038", "finding": "Magic numbers", "team_response": "Disagreed - Intentional", "impact": "negative"},
            {"pr": "PR-1035", "finding": "Unused import", "team_response": "Agreed - Removed", "impact": "positive"},
            {"pr": "PR-1031", "finding": "God class", "team_response": "Partial - Refactoring planned", "impact": "neutral"},
            {"pr": "PR-1028", "finding": "Missing logging", "team_response": "Agreed - Added", "impact": "positive"},
        ]
        st.dataframe(pd.DataFrame(feedback_data), use_container_width=True, hide_index=True)

        st.markdown("### 📊 Feedback Analysis")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Agreement Rate", "78%", "+5%")
        with col2:
            st.metric("False Positive Rate", "12%", "-3%")
        with col3:
            st.metric("Learning Score", "92/100", "+7")

    with tab_history:
        st.subheader("Code History Patterns")
        st.markdown("The agent has analyzed **1,247** past commits and learned:")
        learnings = [
            "✅ Team prefers `snake_case` over `camelCase` for Python functions",
            "✅ Team uses `dataclasses` instead of Pydantic for internal models",
            "✅ Team avoids type hints on private methods",
            "✅ Team uses `logging` module instead of `print` statements",
            "✅ Team prefers composition over inheritance",
            "⚠️ Team has relaxed rules on line length (accepts up to 120 chars)",
            "⚠️ Team allows `# noqa` comments for specific linting exceptions",
        ]
        for l in learnings:
            st.markdown(f"- {l}")

    with tab_settings:
        st.subheader("Adaptation Controls")
        st.slider("Review Strictness", 1, 10, 7, help="Higher = more issues flagged")
        st.slider("False Positive Tolerance", 1, 10, 4, help="Lower = fewer false positives")
        st.checkbox("Learn from approved PRs", value=True)
        st.checkbox("Learn from rejected findings", value=True)
        st.checkbox("Adapt to team naming conventions", value=True)
        st.checkbox("Adapt to team architecture preferences", value=True)

        st.markdown("### 🎯 Custom Rules (Learned)")
        custom_rules = [
            "Ignore unused imports in __init__.py files",
            "Allow async/await in test files without strict timeouts",
            "Skip complexity check for auto-generated code",
        ]
        for rule in custom_rules:
            st.code(rule, language="text")

        if st.button("💾 Save Learning Configuration", type="primary"):
            st.success("✅ Learning configuration saved. Agent will adapt in next review cycle.")


# ============================================================
# FOOTER
# ============================================================

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    <div style='text-align: center; font-size: 0.8rem; color: #666;'>
        <b>AI Code Review Agent v1.0</b><br>
        LangChain · GPT-4 · Semgrep · OSV<br>
        📅 July 2026
    </div>
    """,
    unsafe_allow_html=True,
)