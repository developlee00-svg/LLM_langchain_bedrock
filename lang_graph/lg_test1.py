# 1. 모듈 가져오기
from langgraph.graph import StateGraph, END
# 공유 메모리의 형태를 구정할 때 활용
from typing import TypedDict

# 2. 상태 정의, 데이터를 저장할 그릇, 공유 메모리, 모든 노드에서 사용 가능
'''
[
    {"msg":"...."},
    {"msg":"...."},
    {"msg":"...."}, ...
]
'''
class CustomState(TypedDict):
    msg:str

# 3. 특정 목적의 노드 준비, 작은 단위 Task -> tool(RAGE, MCP, ....)
#    단순한 함수로 구성
def add_prefix( state:CustomState ):
    '''
    기존 상태값에 특정 내용을 앞에 추가
    parameters:
        -state : 공유 메모리, 전역 상태, 랭그래프에서 관리되는 상태
    '''
    return { 'msg': "하이 " + state['msg'] }

def add_surfix( state:CustomState ):
    # 기존 상태값에 특정 내용을 뒤에 추가
    return { 'msg': state['msg'] + " !!" }

# 4. 그래프 연결(구성), 현재는 단방향성임 (간단 구조)
# 4-1. 그래프를 연결할 타겟 (기본 구성, 구조적 틀)
workflow = StateGraph( CustomState ) # CustomState의 형태, 이를 기반한 공유메모리를 활용하여 상태그래프 구성
# 4-2. 노드(task, tool, agent)등을 추가 -> 서클형태 -> 시작, 끝 모름 (설정 전까지)
workflow.add_node("T1", add_prefix)
workflow.add_node("T2", add_surfix)
# 4-3. 시작점 설정
workflow.set_entry_point("T1") # 그래프 호출 진행되면 설정노드가 호출됨 (상태값 전달하여)
# 4-4. 작업 순서를 지정(방향성)
workflow.add_edge('T1', 'T2')  # T1->T2 규칙 지정(방향성 존재함)
# 4-5. 끝점 설정
workflow.add_edge("T2", END)   # T2가 수행이 끝나면 종료
# 4-6. 컴파일 수행 -> Make -> 수행 가능한 형태로 완성
app = workflow.compile()

# 5. 데이터 주입(사용자의 질의 등) -> 그래프 호출 -> 그래프를 순환하면서 요청에 대한 처리 수행
# 데이터의 형태는 공유 메모리 참조
# 데이터 -> 노드 -> 노드 -> END
res = app.invoke({"msg":"랭그래프"})
print(res)
