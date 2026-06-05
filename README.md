# 목표 (기본형)
    - LLM 기반 서비스 구성
    - 주요 기능
        - bedrock 사용 -> LLM 호출 담당
        - LLM 모델 : Claude, OpenAI, Google 사용
    - 웹 프론트 : Streamlit 사용, 파이썬으로만 구성
        - 채팅 화면
    - 백엔드
        - Fastapi 구성
        - 화면 X
        - API 담당 -> bedrock과 통신 역할
    - LangChain
        - 프롬프트 엔지니어링 담당
        - 프롬프트, LLM 호출 등 파이프라인 구축
    - 서비스 주제 : 식사 메뉴 추천

# 목표 (확장형)
    - RAG 도입
    - Vector DB 추가
    - MCP 도입
    - Chain -> Graph 파이프라인 마이그레이션
    - Agent
    - A2A

# 구조
/
L .env              : 환경변수, Bedrock 키
L .gitignore        : 가상환경, .env 등 추가하여 git에 미반영되도록 함.
L requirements.txt  : 패키지
L app.py            : 프론트 담당, Streamlit
L server.py         : 백엔드 담당, FastAPI
L llm/__init__.py         : bedrock 통신 모듈

# 세팅
- 가상환경 구축
    ```
        python -m venv llm_venv
    ```
- 활성화
    ```
        # 윈도우
        ./llm_venv/Scripts/activate
    ```
- 패키지 설치
    ```
        (llm_venv) > pip install -r requirements.txt

        # 백엔드 구성, bedrock 호출
        fastapi
        # fastapi 구동
        uvicorn
        # 프론트 구성
        streamlit
        # 프론트 -> 백엔드 요청
        requests
        # AWS SDK
        boto3
        # 랭체인 AWS 전용
        langchain-aws
        # 랭체인 코어 라이브러리
        langchain-core
        # 환경변수, .env 로드
        python-dotenv
    ```

# 환경변수
- .env
    ```
    AWS_REGION='us-east-1'
    MODEL_ID='google.gemma-3-27b-it'
    AWS_BEARER_TOKEN_BEDROCK='bedrock-api-key-YmVkcm9ja...'
    ```

# 구동
- 백엔드 : server.py
    ```
        uvicorn server:app --reload --port 8000
    ```
- 프론트 : app.py
    ```
        streamlit run app.py
    ```

# RAG
- 검색 증강
    - LLM이 한 번도 접하지 못한 데이터 (회사 데이터, 개인 데이터, LLM 생성 이후 발생한 데이터 등) 활용할 수 있는 방안
    - LLM학습 시 데이터에 대한 보안 이슈 등으로 인해 동원되지 않은 데이터에 대해 LLM이 추론하기에는 한계가 있음
        - 파인튜닝 -> 신규 학습, 모델 공개 등을 신뢰하기 어려움, 비용이 많이 발생함.
        - RAG -> 추론 요청 시 사내 데이터를 추가하여 전달 -> LLM 제공하는 회사에 대한 신뢰성 문제때문에 진행하기 어려움
        - 최신 움직임 : Edge -> 사내 구축 -> 클라우드 중심 -> 온프레미스, 디바이스 AI 모델 이동 움직임
        - Vector DB

- 사내 데이터를 노출하기 싫고 LLM의 강력한 추론/생성 등의 능력치는 사용하고 싶을 때 RAG 사용
- LLM이 훈련하지 않은 최신 정보, 기업 내부 데이터에 대한 정확하고 신뢰성 있는 답변을 생성할 수 있는 기술
- 상대적으로 파인튜닝에 비해서 비용이 효율적임. Vector DB 업데이트만 해주면 됨
- 추가 설치 패키지
```
    langchain-community
    faiss-cpu
    langchain
```

# Vector DB
- 장기기억, RAG를 위한 저장소/검색 기능 제공, 유사도 기능 제공
- 데이터 : 자연어를 벡터화하여(토크나이저를 통해) 사용
- 제품
    - Pinecone : 무료로 계정 당 DB 생성 1개만 가능
    - Milvus
    - Qdrant
    - Chroma/FAISS : 메모리 기반

- 토크나이저 필요 -> BedrockEmbedding을 이용해서 모델만 교체해주면 됨.


# 랭그래프(LangGraph)
- LLM을 활용하여 복잡한 다중 에이전트 시스템, 워크플로우 빌드를 도와주는 오픈소스 프레임워크
- 랭체인에서 만든 라이브러리
- 비교
    - 워크플로우를 일직선으로 생각하면 LangChain 구조 생각하면 됨
    - 워크플로우가 그래프라고 하면 LangGraph 구조
- 구성
    - 노드(Node) : 실제 수행할 작업(Task, 액션) 단위
        - 프롬프트 실행, 파이썬 코드 실행, API 호출 등
        - 특정 수행 목적을 가진 에이전트(어떠한 작업을 수행하는 단위, 규모는 제각각)
    - 간선(Edge) : 노드와 노드를 연결하는 경로
        - A 노드의 작업이 끝나면 B 노드로 이동하여 작업을 시행해라 -> 이런 `규칙` 규정해주는 역할
        - 조건에 따라 특정 노드로 이동하여 작업 수행 -> `조건`을 제시함
    - 상태관리(State) : 그래프 전체를 관통하는 공유메모리
        - 노드에서 작업이 완료되고 특정값, 상태를 공유메모리에 업데이트하면 다른 노드가 이를 액세스하여 진행 가능
- 사용 이유
    - 체인은 단방향임 -> Looping(순환)이 어려움(문제 발생 시 이전 노드로 다시 돌아가기가 어려움.)
    - 체인 사용 시 사람의 개입이 있을 때 (승인, 디버깅 등) 일시정지 / 재개를 구현하기가 어렵다.
    - 역할 분담 -> 에이전트의 규모에 따라서는 협업이 필요함. -> 단방향을 절차적으로 진행하기 때문에 협업하는 구조가 수직적이게 됨.
    - 정리 : 반복 루프 가능, 인간 개입 수월, 다중 에이전트(A2A) 협업 수월
- 설치
    ```
        # requirements.txt
        langgraph
        pip install -r requirements.txt
    ```

# Agent, A2A(Agent to Agent) 아키텍쳐
- 개요
    - 어떤 작업은 하나의 거대한 모델(LLM)이 모두 처리하는 것이 아님. -> 전문화된 페르소나를 가진 에이전트들이 서로 결과물을 입력받아서 작업을 고도화하는 방식으로 협업함.
        - User Task : 사용자가 주제를 던짐
        - Agent A (Developer) : 요청을 받아서 1차 코드 작성
        - Agent B (Reviewer) : 앞에서 작성된 코드를 받아서 분석, 보안 취약점 등 체크 리뷰(지적)
        - Feedback Loop : Agent A는 Agent B의 리뷰를 바탕으로 코드를 수정 -> 반복

- 구성
    - A2A_langchain
    - A2A_langGraph
- 특징
    - 순차적 협업 패턴 (Sequential Colaboration)
        - 에이전트 정의
            - Developer Agent : '구현'에 집중하는 프롬프트를 가짐. 창의적, 생산적인 역할
            - Reviewer Agent : '비판', '분석', '평가'에 집중하는 프롬프트를 가짐. 논리적, 검증적인 역할
            - 체크 사항 : Claude/코텍스는 성능이 좋아서 한번에 완료될 수도 있으므로 주니어 개발자로 설정하겠음.
        - 메세지 전달
            - 하나의 Agent의 출력이 다른 Agent의 입력이 됨.
        - 피드백 루프 작동
             - 피드백 루프 : 일을 지시하고 마무리 되는 것이 아니라 리뷰 결과에 따라 행동 결정 (작업을 더 해야하지 말지)
            - 카운트 부여를 통해 반복 횟수를 제한할 수도 있음

# MCP (Model Context Protocol)
- 개요
    - AI 기업 앤프로픽 최초 개발 (2024.11)
    - 오픈소스 프로토콜
- 목적
    - LLM 활용의 한계   
        - 특정 데이터, 개발 도구(DB등) 연결할려면 개별적이 API 커스텀 구성하여 연동 코드 매번 작성, 라이브러리 구축필요
        - 시간/비용 발생. 비효율적
        - 이것을 표준화시켜서 (USB-C)와 같은 방식으로 한번만 구현하면 어떤 앱이든 플러그인 형태로 바로 연결되도록 고안
    - 소유권
        - 오픈소스로 개발 -> 2025.12 -> 리눅스재단 예하 -> 에이전틴 AI 재단 이관
            - 참여 : 오픈AI, 구글 딥마인드, MS, 젯브레인,... 
        - https://github.com/modelcontextprotocol
    - 결론
        - AI 어플리케이션의 도구(툴) 통합을 표준화, 간소화
- 시스템에 대한 전체 아키텍쳐
```
# 비동기 처리 필수임.(async, await 등)
사용자의 프롬프트 -> 랭체인/랭그래프 -> LLM판단 -> 도구 사용이 필요하다면 모구 목록에서 선택 -> 외부도구(MCP 요청, MCP Client가 담당) -> Adapter(파이썬->JSON-RPC 2.0) -> MCP Server -> 비즈니스 로직 수행 -> 응답 -> (JSON-RPC 2.0 -> 파이썬) -> MCP Client 응답 -> LLM 응답 -> 다음 노드/단계로 진행 -> ...(반복)
```

# 구현(3단계)
## 필요 패키지 설치
```
# 추가
mcp==1.27.2
botocore
langsmith
pydantic
# 가상환경 활성화 후 설치
./llm_venv/Scripts/activate
python install -r requirements.txt
```
## 1단계 심플 구성 (통신에 집중)
- MCP Client <-> MCP Server

- MCP Server
    - ./mcp/server.py
    