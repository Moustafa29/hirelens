"""Skill name normalisation, so 'pytorch', 'Pytorch' and 'PyTorch' count as the same skill when matching."""

import re

# Lower-cased alias -> canonical name. Extend as new variants show up in real CVs and job posts.
ALIASES = {
    "pytorch": "PyTorch",
    "torch": "PyTorch",
    "tensorflow": "TensorFlow",
    "tf": "TensorFlow",
    "keras": "Keras",
    "scikit-learn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "hugging face": "Hugging Face Transformers",
    "huggingface": "Hugging Face Transformers",
    "hugging face transformers": "Hugging Face Transformers",
    "transformers": "Hugging Face Transformers",
    "opencv": "OpenCV",
    "cv2": "OpenCV",
    "yolo": "YOLO",
    "yolov8": "YOLO",
    "fastapi": "FastAPI",
    "flask": "Flask",
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "pgvector": "pgvector",
    "sql": "SQL",
    "nosql": "NoSQL",
    "mongodb": "MongoDB",
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "k8s": "Kubernetes",
    "git": "Git",
    "github": "GitHub",
    "linux": "Linux",
    "aws": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "azure": "Azure",
    "python": "Python",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "javascript/typescript": "JavaScript",
    "pandas": "pandas",
    "numpy": "NumPy",
    "langchain": "LangChain",
    "langgraph": "LangGraph",
    "llamaindex": "LlamaIndex",
    "faiss": "FAISS",
    "rag": "RAG",
    "retrieval-augmented generation": "RAG",
    "llm": "LLMs",
    "llms": "LLMs",
    "large language models": "LLMs",
    "llm api": "LLM APIs",
    "llm apis": "LLM APIs",
    "openai": "OpenAI API",
    "openai api": "OpenAI API",
    "rest": "REST APIs",
    "rest api": "REST APIs",
    "rest apis": "REST APIs",
    "ci/cd": "CI/CD",
    "onnx": "ONNX",
    "tensorrt": "TensorRT",
    "nlp": "NLP",
    "computer vision": "Computer Vision",
    "cv": "Computer Vision",
}


def _key(skill: str) -> str:
    # Drop bracketed details like "TensorRT (FP16/INT8)" and squeeze spaces.
    base = re.sub(r"\(.*?\)", "", skill).strip().lower()
    return re.sub(r"\s+", " ", base)


def normalize_skill(skill: str) -> str:
    key = _key(skill)
    return ALIASES.get(key, skill.strip())


def normalize_skills(skills: list[str]) -> list[str]:
    """Normalise names and drop duplicates, keeping the original order."""
    seen: set[str] = set()
    result = []
    for skill in skills:
        name = normalize_skill(skill)
        if name and name.lower() not in seen:
            seen.add(name.lower())
            result.append(name)
    return result
