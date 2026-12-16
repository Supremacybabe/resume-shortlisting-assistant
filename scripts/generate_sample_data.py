"""Generate the deterministic, fully synthetic AI-12 candidate dataset."""
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "candidates.csv"

PROFILES = [
    ("Bachelor's", 2, "Python; SQL; Pandas; Statistics; Machine Learning; Scikit-learn", "customer churn prediction", "Google Data Analytics; Python Certificate"),
    ("Master's", 4, "Python; SQL; Machine Learning; TensorFlow; Deep Learning; NLP", "NLP sentiment classification", "TensorFlow Developer Certificate"),
    ("Bachelor's", 1, "JavaScript; React; HTML; CSS; Node.js; Git", "responsive e-commerce application", "Meta Front-End Developer"),
    ("Bachelor's", 3, "Docker; Kubernetes; Linux; AWS; CI/CD; Python", "container deployment automation", "AWS Certified Cloud Practitioner"),
    ("Master's", 5, "Python; SQL; Power BI; Excel; Statistics; Data Visualization", "sales dashboard and forecasting", "Microsoft Power BI Data Analyst"),
    ("Bachelor's", 2, "Java; Spring Boot; SQL; REST API; Git; Docker", "inventory management backend", "Oracle Java Foundations"),
    ("Bachelor's", 0.5, "Python; Pandas; NumPy; Matplotlib; Statistics", "public transport data analysis", "None"),
    ("Master's", 6, "AWS; Terraform; Docker; Kubernetes; Linux; Monitoring", "cloud infrastructure automation", "AWS Solutions Architect Associate"),
    ("Bachelor's", 2, "Python; SQL; NLP; Scikit-learn; Data Visualization", "support ticket classification", "IBM AI Engineering"),
    ("Diploma", 1, "HTML; CSS; JavaScript; React; Git", "portfolio website", "None"),
    ("Master's", 3, "Python; Machine Learning; PyTorch; Deep Learning; Statistics", "image classification model", "DeepLearning.AI"),
    ("Bachelor's", 4, "Linux; Bash; Networking; Docker; Kubernetes; Ansible", "server monitoring dashboard", "Linux Foundation Certified IT Associate"),
]
PROJECTS = ["retail demand forecasting", "fraud detection analytics", "student performance prediction",
            "customer segmentation", "inventory dashboard", "traffic sign recognition",
            "sales insights portal", "cloud deployment automation", "support ticket classification",
            "employee attrition analysis", "movie recommendation engine", "network monitoring dashboard"]

def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(46):
        degree, base_exp, skills, _, certs = PROFILES[i % len(PROFILES)]
        exp = base_exp + (i // len(PROFILES)) * 0.5
        project = f"Developed a {PROJECTS[i % len(PROJECTS)]} project using {', '.join(skills.split('; ')[:3])}."
        rows.append([f"C{i+1:03d}", degree, exp, skills, project, certs])
    # Deliberately identical profiles for the required tie/stability edge case.
    duplicate = ["Bachelor's", 3, PROFILES[0][2],
                 "Built a customer churn prediction model with feature engineering and model evaluation.",
                 "Google Data Analytics; Python Certificate"]
    rows.extend([["C047", *duplicate], ["C048", *duplicate]])
    with OUTPUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "degree", "experience_years", "skills", "projects", "certifications"])
        writer.writerows(rows)
    print(f"Wrote {len(rows)} synthetic candidates to {OUTPUT}")

if __name__ == "__main__":
    main()
