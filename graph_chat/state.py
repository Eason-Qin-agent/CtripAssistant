from typing import TypedDict, Annotated

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages


#定义状态类
class State(TypedDict):
    '''
     messages 消息列表
     user_id  用户信息
    '''
    messages: Annotated[list[AnyMessage], add_messages]
    user_id: str