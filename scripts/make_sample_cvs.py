"""Generate fictional sample CVs for demos and ranking tests.

Run from the project root:  python -m scripts.make_sample_cvs
Writes PDFs to eval/sample_cvs/. All people and details are invented.
"""

from pathlib import Path

from fpdf import FPDF

OUT = Path(__file__).resolve().parent.parent / "eval" / "sample_cvs"

CANDIDATES = [
    {
        "file": "01_backend_python.pdf",
        "name": "Omar Hassan",
        "headline": "Backend Engineer, 3 years",
        "skills": "Python, FastAPI, PostgreSQL, Redis, Docker, Kafka, Git, pytest, AWS",
        "experience": [
            (
                "Backend Engineer, Nile Payments",
                "2023-01 to present",
                [
                    "Built async FastAPI services handling 2M requests a day with PostgreSQL and Redis caching.",
                    "Moved order events to Kafka, cutting checkout failures by 30%.",
                    "Wrote integration tests with pytest and Docker Compose; CI on GitHub Actions.",
                ],
            ),
            (
                "Junior Python Developer, Delta Soft",
                "2021-09 to 2022-12",
                [
                    "Maintained Django REST APIs and PostgreSQL migrations.",
                ],
            ),
        ],
        "projects": [
            ("Invoice OCR API", "FastAPI service calling the OpenAI API to extract invoice fields into JSON.")
        ],
    },
    {
        "file": "02_llm_engineer.pdf",
        "name": "Salma Youssef",
        "headline": "LLM Engineer, 2 years",
        "skills": (
            "Python, LangChain, OpenAI API, Claude API, RAG, pgvector, PostgreSQL, FastAPI, "
            "sentence-transformers, Docker"
        ),
        "experience": [
            (
                "AI Engineer, Cairo Legal Tech",
                "2024-02 to present",
                [
                    "Shipped a RAG assistant over 50k legal documents using pgvector and hybrid search with reranking.",
                    "Built LLM evaluation sets and cut hallucinated citations from 12% to 3%.",
                    "Served models behind FastAPI with streaming responses and prompt caching.",
                ],
            ),
        ],
        "projects": [
            ("Arabic FAQ bot", "sentence-transformers embeddings with a Claude API answer step and guardrails.")
        ],
    },
    {
        "file": "03_computer_vision.pdf",
        "name": "Karim Adel",
        "headline": "Computer Vision Engineer, 2 years",
        "skills": "Python, PyTorch, OpenCV, YOLO, TensorRT, ONNX, NVIDIA Jetson, Docker, C++",
        "experience": [
            (
                "CV Engineer, Smart Gate Systems",
                "2024-03 to present",
                [
                    "Trained YOLO models for licence-plate detection at 96% mAP.",
                    "Deployed on NVIDIA Jetson with TensorRT INT8, reaching 40 FPS.",
                ],
            ),
        ],
        "projects": [("Crowd counter", "Density-map CNN in PyTorch with OpenCV preprocessing.")],
    },
    {
        "file": "04_data_scientist.pdf",
        "name": "Nour Ibrahim",
        "headline": "Data Scientist, 4 years",
        "skills": "Python, SQL, pandas, scikit-learn, XGBoost, Spark, Power BI, Airflow, Snowflake",
        "experience": [
            (
                "Data Scientist, Retail Group Egypt",
                "2022-01 to present",
                [
                    "Built demand-forecasting models with XGBoost across 300 stores, reducing stockouts by 18%.",
                    "Wrote Spark jobs and Airflow pipelines feeding Snowflake.",
                ],
            ),
            ("Data Analyst, Telecom Co", "2020-06 to 2021-12", ["Power BI dashboards and SQL reporting."]),
        ],
        "projects": [("Churn model", "scikit-learn churn classifier with SHAP explanations.")],
    },
    {
        "file": "05_frontend.pdf",
        "name": "Mariam Fathy",
        "headline": "Frontend Developer, 3 years",
        "skills": "JavaScript, TypeScript, React, Next.js, Tailwind CSS, Jest, Figma, Git",
        "experience": [
            (
                "Frontend Developer, Pixel Web Agency",
                "2023-01 to present",
                [
                    "Built Next.js storefronts with Lighthouse scores above 95.",
                    "Created a shared React component library with Storybook and Jest tests.",
                ],
            ),
        ],
        "projects": [("Habit tracker", "React Native app with offline sync.")],
    },
    {
        "file": "06_devops.pdf",
        "name": "Youssef Samir",
        "headline": "DevOps Engineer, 5 years",
        "skills": "Kubernetes, Docker, Terraform, AWS, GitHub Actions, Prometheus, Grafana, Linux, Bash, Python",
        "experience": [
            (
                "DevOps Engineer, Cloud Hosting Co",
                "2021-01 to present",
                [
                    "Ran 40 microservices on Kubernetes (EKS) with Terraform-managed AWS infrastructure.",
                    "Built CI/CD with GitHub Actions and cut deploy time from 40 to 8 minutes.",
                ],
            ),
        ],
        "projects": [("Cost dashboard", "Prometheus and Grafana dashboards for AWS spend per team.")],
    },
]


def write_cv(c: dict, path: Path) -> None:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, c["name"], new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=11)
    email = c["name"].lower().replace(" ", ".") + "@example.com"
    pdf.cell(0, 6, f"{c['headline']} | {email} | Cairo, Egypt", new_x="LMARGIN", new_y="NEXT")

    def section(title: str) -> None:
        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", size=10)

    section("Skills")
    pdf.multi_cell(0, 5, c["skills"], new_x="LMARGIN", new_y="NEXT")
    section("Experience")
    for role, dates, bullets in c["experience"]:
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 6, f"{role} ({dates})", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", size=10)
        for b in bullets:
            pdf.multi_cell(0, 5, f"- {b}", new_x="LMARGIN", new_y="NEXT")
    section("Projects")
    for name, desc in c["projects"]:
        pdf.multi_cell(0, 5, f"{name}: {desc}", new_x="LMARGIN", new_y="NEXT")
    section("Education")
    pdf.multi_cell(0, 5, "B.Sc. Computer Science, Cairo University", new_x="LMARGIN", new_y="NEXT")
    pdf.output(str(path))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for c in CANDIDATES:
        write_cv(c, OUT / c["file"])
        print(f"Wrote {OUT / c['file']}")


if __name__ == "__main__":
    main()
