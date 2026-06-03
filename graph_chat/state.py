from typing import TypedDict, Annotated, Optional, Literal

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages



def update_dialog_stack(left: list[str], right: Optional[str]) -> list[str] :
    """
     更新对话状态栈
    :param left: 当前的对话栈
    :param right:  想要添加到栈中的新状态 如果是pop则弹出栈顶元素，否则加入到栈
    :return:
    """
    if right is None:
        return left
    if right == "pop":
        return left[:-1]
    return left + [right]


#定义状态类
class State(TypedDict):
    '''
     messages 消息列表
     user_id  用户信息
     dialog_state 对话状态栈（核心）
    '''
    # 消息列表：自动合并新消息（LangGraph内置功能）
    messages: Annotated[list[AnyMessage], add_messages]
    # 用户唯一标识
    user_id: str
    # 对话状态栈：绑定update_dialog_stack函数实现自动更新
    dialog_state: Annotated[
        list[
            # 限定只能是这5种状态值，避免非法值
            Literal[
                "assistant",        # 基础助手状态
                "update_flight",    # 更新机票
                "book_car_rental",  # 预订租车
                "book_hotel",       # 预订酒店
                "book_excursion",   # 预订短途行程
            ]
        ],
        update_dialog_stack  # 状态更新器：调用我们定义的函数
    ]