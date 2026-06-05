'''
- Agent 개발
    - Langchain, LangGraph 구성
    - Bedrock 기반 LLM 사용
    - MCP를 이용하여 tool 사용
'''

# 모듈 가져오기
import os
import boto3
import asyncio
from dotenv import load_dotenv

from langchain_aws import ChatBedrock
from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool
from langgraph.graph import StateGraph, END, MessagesState
from langgraph.prebuilt import ToolNode

from mcp_tools_adaptor import MCPClient


# 2. 환경변수 로드
load_dotenv()

# 3. BedrockMCPAgent 클래스 구성
class BedrockMCPAgent:
    def __init__(self, server_script: str = 'server.py', use_bedrock:bool=True):
        self.server_script = server_script
        self.use_bedrock = use_bedrock
        self.llm = None # ChatBedrock
        self.tools = []
        self.graph = None # LangGraph workflow, LLM/도구 등 배치하는 그래프
        self.mcp_adaptor = None # mcp_tools_adaptor 내 객체와 MCP 서버 연동

    
    # 초기화
    async def initialize(self):
        # MCP Tool 로드
        print(f'MCP Server와 연결 중...')

        # mcp_tools_adaptor.py와 작업 기술
        self.mcp_
        # LLM 생성
        print(f'LLM 초기화 중...')
        self._init_llm()

        # LangGraph 기반 에이전트 구성
        print(f'LangGraph Agent 구성 중...')
        self._setup_graph()
        
        print(f'구성 완료 \n 프롬프트 입력 대기 중...')
        return self
    # LLM 생성
    async def _init_llm(self):
        try:
            self.llm = ChatBedrock( 
                model_id = os.getenv('MODEL_ID'),
                client       = boto3.client('bedrock-runtime', region_name=os.getenv('AWS_REGION') ),
                model_kwargs = {"temperature":0.7, "max_tokens":2000}
            )
            print('Bedrock LLM 객체 생성 완료')
        except Exception as e:
            # 다른 모델 사용, 특정 회사 모델 직접 사용(클로드, gpt, 제미나이 등)해도 됨.
            # 특정 회사 라이버르러 설치하면 가능
            # pip install anthropic
            # from langchain_anthropic imoprt ChatAnthropic
            print(f'Bedrock LLM 객체 생성 실패 {e}')

    # 그래프 구성
    def _setup_graph(self):
        # 1. LLM에 MCP 도구들 바인딩 -> llm_with_tools 구성
        llm_with_tools = self.llm.bind_tools(self.tools)
        # 2. 상태(공유 메모리)를 가진 그래프 생성
        workflow = StateGraph(MessagesState)

        # 3. 그래프 노드 추가(MCP 도구 호출, LLM 도구)
        # 함수 내부에 함수가 존재 -> 내부함수, 함수 내부에서만 사용 가능함. 외부사용은 X
        def call_agent(state:MessagesState) -> dict:
            '''
            LLm 호출하여 Tool 선택, 응답 생성
            '''
            messages = state['messages']
            # 필요하면 퓨샷 등 추가
            res = llm_with_tools.invoke(messages)
            # 응답 내용을 메시지로 구성
            return {'messages':[res]}
            
        # 툴 노드 생성
        tool_node = ToolNode(self.tools)
        workflow.add_node('agent', call_agent)
        workflow.add_node('tools', tool_node)

        # 4. Edge(규칙, 순서, 시작, 종료 등) 설정(정의)
        # 시작점
        workflow.set_entry_point('agent') # LLM이 1차 판단을 함
        def 조건부함수(state:MessagesState) -> str:
            '''
            tool_calls 값을 체크하여 툴로 진행할지 끝낼지 판단함
            '''
            messages = state['messages']
            # 마지막 메시지
            last_msg = messages[-1]
            if hasattr(last_msg, 'tool_calls') and last_msg.tool_calls: # 키값을 가지고 있고 내용을 가지고 있으면
                # 도구를 사용하라는 의미
                return 'tools'
            return 'end'
        
        # 판단 -> 조건부
        workflow.add_conditional_edges(
            'agent',
            조건부함수,
            {
                "tools":'tools',
                "end" : END
            }
        )
        # 방향성
        workflow.add_edge('tools', 'agent') # tools 노드에 진입하면 반드시 agent 노드로 이동하는 방향성
        # 5. 그래프 컴파일
        self.graph = workflow.compile()
        pass

    # 사용자 요청 처리(프롬프트)
    async def process_query(self, user_input:str) -> str:
        print(f'\n사용자 입력 : {user_input}\n')
        # 1. 메시지 구성
        messages = [HumanMessage(content=user_input)]

        # 2. 메시지 전달하여 그래프 실행
        try:
            # 그래프 실행
            result = self.graph.invoke({"messages":messages})

            # 최종 메시지 추출
            last_msg = result['messages'][-1]
            if hasattr(last_msg, 'content'):
                res = last_msg.content
            else:
                res = str(last_msg)
            print(f'\n 에이전트 응답 {res}')
            return res
        except Exception as e:
            msg = f'\n 메시지 처리 중 에러 발생 {e}'
            print(msg)
            return msg

    # 메모리 정리
    pass
# 4. 메인함수
async def main():
    # BedrockMCPAgent 에이전트 생성
    agent = BedrockMCPAgent() # 기본값 : 'server.py'
    try: # MCP 서버 연동 -> I/O -> 예외처리
        agent.initialize()
        # 사용자 입력 대기(프롬프트) -> 방식에 따라 무한루프로 해도 되고 1회성만 해도 됨.
        query = input('\n 프롬프르 입력 : ').strip()
        # BedrockMCPAgent 에이전트의 `사용자 요청 처리` 함수 호출
        if query :
            await agent.process_query(query)
    except Exception as e:
        print('main() 오류 발생 {e}')
    finally:
        # 뒷정리
        await agent.cleanup() # MCP 서버와 연결된 세션, 스트림 모두 해제
    pass


# 5. 서비스가동
if __name__ == '__main__':
    asyncio.run(main())