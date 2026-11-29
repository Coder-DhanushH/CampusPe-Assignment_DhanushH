"""
Skill taxonomy (hand-written, ~80 skills, 8 job categories).

Why hand-written? Every line can be explained in the interview, and there is
no licensing question. It is deliberately small: unseen skills are handled
later (Step 2/3) by a similarity fallback, NOT by growing this list.

Three things live here:
  1. SKILL_ALIASES : canonical skill -> surface forms seen in real text
  2. CATEGORIES    : job family -> titles, core skills
  3. RELATED       : groups of skills that are similar but NOT interchangeable
                     (React ~ Angular). Used to build "near-miss" candidates
                     and to give partial credit in the rubric.
"""

SKILL_ALIASES = {
    # --- data / ML ---
    "python": ["Python", "Python 3"],
    "machine learning": ["Machine Learning", "ML"],
    "scikit-learn": ["scikit-learn", "sklearn"],
    "pandas": ["Pandas"],
    "numpy": ["NumPy"],
    "sql": ["SQL"],
    "statistics": ["Statistics", "statistical analysis"],
    "deep learning": ["Deep Learning"],
    "pytorch": ["PyTorch"],
    "tensorflow": ["TensorFlow"],
    "nlp": ["NLP", "Natural Language Processing"],
    "spark": ["Apache Spark", "PySpark"],
    # --- backend ---
    "java": ["Java"],
    "spring boot": ["Spring Boot", "Spring"],
    "django": ["Django"],
    "flask": ["Flask"],
    "node.js": ["Node.js", "NodeJS"],
    "postgresql": ["PostgreSQL", "Postgres"],
    "mysql": ["MySQL"],
    "mongodb": ["MongoDB", "Mongo"],
    "rest api": ["REST API", "RESTful APIs", "REST"],
    "docker": ["Docker"],
    "microservices": ["Microservices", "microservice architecture"],
    "redis": ["Redis"],
    "kafka": ["Kafka", "Apache Kafka"],
    # --- frontend ---
    "javascript": ["JavaScript", "JS"],
    "typescript": ["TypeScript", "TS"],
    "react": ["React", "React.js", "ReactJS"],
    "angular": ["Angular", "AngularJS"],
    "vue": ["Vue", "Vue.js"],
    "html": ["HTML", "HTML5"],
    "css": ["CSS", "CSS3"],
    "redux": ["Redux"],
    "webpack": ["Webpack"],
    "jest": ["Jest"],
    "tailwind css": ["Tailwind CSS", "Tailwind"],
    "git": ["Git", "GitHub"],
    # --- devops ---
    "kubernetes": ["Kubernetes", "K8s"],
    "aws": ["AWS", "Amazon Web Services"],
    "azure": ["Azure", "Microsoft Azure"],
    "terraform": ["Terraform"],
    "jenkins": ["Jenkins"],
    "linux": ["Linux"],
    "ansible": ["Ansible"],
    "ci/cd": ["CI/CD", "CI CD pipelines"],
    "bash": ["Bash", "shell scripting"],
    "prometheus": ["Prometheus"],
    # --- data analyst ---
    "excel": ["Excel", "MS Excel", "Microsoft Excel"],
    "tableau": ["Tableau"],
    "power bi": ["Power BI", "PowerBI"],
    "data visualization": ["Data Visualization", "data visualisation"],
    "r": ["R programming", "R language"],
    "looker": ["Looker"],
    "etl": ["ETL", "ETL pipelines"],
    # --- QA ---
    "selenium": ["Selenium"],
    "cypress": ["Cypress"],
    "test automation": ["Test Automation", "automated testing"],
    "junit": ["JUnit"],
    "pytest": ["PyTest"],
    "postman": ["Postman"],
    "api testing": ["API Testing"],
    "jira": ["Jira"],
    "manual testing": ["Manual Testing"],
    # --- mobile (held-out category) ---
    "kotlin": ["Kotlin"],
    "swift": ["Swift"],
    "android sdk": ["Android SDK", "Android"],
    "ios": ["iOS", "iOS development"],
    "flutter": ["Flutter"],
    "dart": ["Dart"],
    "react native": ["React Native"],
    "firebase": ["Firebase"],
    # --- cybersecurity (held-out category) ---
    "networking": ["Networking", "TCP/IP"],
    "siem": ["SIEM"],
    "penetration testing": ["Penetration Testing", "pen testing"],
    "owasp": ["OWASP"],
    "firewalls": ["Firewalls", "firewall configuration"],
    "incident response": ["Incident Response"],
    "splunk": ["Splunk"],
    "cryptography": ["Cryptography"],
    "wireshark": ["Wireshark"],
}

CATEGORIES = {
    "data_science": {
        "titles": ["Data Scientist", "Machine Learning Engineer", "AI Engineer"],
        "core": ["python", "machine learning", "scikit-learn", "pandas", "numpy", "sql",
                 "statistics", "deep learning", "pytorch", "tensorflow", "nlp", "spark"],
    },
    "backend": {
        "titles": ["Backend Developer", "Java Developer", "Software Engineer"],
        "core": ["java", "spring boot", "python", "django", "flask", "node.js", "sql",
                 "postgresql", "mysql", "mongodb", "rest api", "docker", "microservices",
                 "redis", "kafka"],
    },
    "frontend": {
        "titles": ["Frontend Developer", "React Developer", "UI Engineer"],
        "core": ["javascript", "typescript", "react", "angular", "vue", "html", "css",
                 "redux", "webpack", "jest", "tailwind css", "git"],
    },
    "devops": {
        "titles": ["DevOps Engineer", "Cloud Engineer", "Site Reliability Engineer"],
        "core": ["docker", "kubernetes", "aws", "azure", "terraform", "jenkins", "linux",
                 "ansible", "ci/cd", "git", "bash", "prometheus", "python"],
    },
    "data_analyst": {
        "titles": ["Data Analyst", "Business Analyst", "BI Analyst"],
        "core": ["excel", "sql", "tableau", "power bi", "python", "statistics",
                 "data visualization", "r", "looker", "pandas", "etl"],
    },
    "qa": {
        "titles": ["QA Engineer", "Test Automation Engineer", "SDET"],
        "core": ["selenium", "cypress", "test automation", "junit", "pytest", "postman",
                 "api testing", "jira", "manual testing", "sql", "java", "python"],
    },
    # ---- held out of train/val completely: used to test "unseen roles" ----
    "mobile": {
        "titles": ["Android Developer", "iOS Developer", "Mobile App Developer"],
        "core": ["kotlin", "swift", "android sdk", "ios", "flutter", "dart",
                 "react native", "firebase", "java", "git", "rest api"],
    },
    "cybersecurity": {
        "titles": ["Security Analyst", "SOC Analyst", "Penetration Tester"],
        "core": ["networking", "siem", "penetration testing", "linux", "python", "owasp",
                 "firewalls", "incident response", "splunk", "cryptography",
                 "wireshark", "bash"],
    },
}

SEEN_CATEGORIES = ["data_science", "backend", "frontend", "devops", "data_analyst", "qa"]
UNSEEN_CATEGORIES = ["mobile", "cybersecurity"]

# Similar-but-not-the-same. Having one of these is NOT having the other.
RELATED_GROUPS = [
    {"react", "angular", "vue"},
    {"pytorch", "tensorflow"},
    {"postgresql", "mysql"},
    {"aws", "azure"},
    {"selenium", "cypress"},
    {"tableau", "power bi", "looker"},
    {"java", "kotlin"},
    {"django", "flask"},
    {"junit", "pytest"},
    {"flutter", "react native"},
]


def related_to(skill):
    """Skills similar to `skill` (excluding itself)."""
    out = set()
    for g in RELATED_GROUPS:
        if skill in g:
            out |= g - {skill}
    return out


# sanity: every skill used anywhere must have aliases
for _c in CATEGORIES.values():
    for _s in _c["core"]:
        assert _s in SKILL_ALIASES, f"missing aliases for {_s}"
for _g in RELATED_GROUPS:
    for _s in _g:
        assert _s in SKILL_ALIASES, f"missing aliases for {_s}"
