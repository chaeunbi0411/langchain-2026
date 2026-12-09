import os
from pathlib import Path
from dotenv import load_dotenv
HERE = Path(__file__).resolve().parent
load_dotenv(HERE / ".env")
INDEX = os.getenv("BOT_INDEX", "index_my")
INDEX_DIR = HERE / INDEX
USE_RAG = True
USE_MCP = True
BOT_INTRO = "StudyBot - 전공 개념 이해 및 지식 연계"
TOPIC = "전공학습"
TOPIC_DESC = "전공 개념의 정의, 원리, 예시, 관련 과목, 프로그래밍, AI, 데이터베이스 등 강의자료 질문"
TOPIC_EXAMPLES = ["임베딩이 뭐냐", "CNN 원리 설명해줘", "SQL JOIN은 어떻게 쓰나요?"]
DOC_NAME = "1~3학년 전공 강의자료"
REWRITE_HINT = "핵심 전공 용어와 영어 원어"
REWRITE_EXAMPLE = "'임베딩이 뭐야?' → '임베딩 embedding 개념 정의 원리'"
SEARCH_TERMS = {
    "임베딩": "embedding 텍스트 임베딩 벡터 표현 의미 유사도",
    "cnn": "합성곱 신경망 필터 커널 특징 맵 풀링 convolutional neural network",
    "어텐션": "attention 트랜스포머 Q K V self-attention masked multi-head cross-attention",
    "attention": "attention 트랜스포머 Q K V self-attention masked multi-head cross-attention",
}
LEARNING_QUERIES = {
    "attention": (
        "트랜스포머 디코더 masked multi-head self-attention causal mask encoder-decoder cross-attention",
        "벡터 내적 행렬곱 선형대수 기초",
        "신경망 가중치 활성화 함수 소프트맥스 확률",
        "자연어처리 Transformer BERT GPT 인코더 디코더 self-attention",
    ),
}
CITE_EXAMPLE = "학년/학기/과목/파일명 p.3"
TOPIC_HELP = "개념 설명, 쉬운 예시, 학년별 연결, 복습 순서와 출처를 제공합니다."
DEMO = [
    ("A", "임베딩이 뭐야?"),
    ("A", "그럼 그거 RAG에서는 어떻게 쓰여?"),
    ("B", "임베딩의 학습 위치만 찾아줘"),
]
def source_label(doc):
    m = doc.metadata
    where = m.get("source", "?")
    if "page" in m: where += f" p.{m['page']}"
    if "slide" in m: where += f" 슬라이드 {m['slide']}"
    if "row" in m: where += f" 행{m['row']}"
    return where
