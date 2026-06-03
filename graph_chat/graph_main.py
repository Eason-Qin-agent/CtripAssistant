import uuid

from langchain_core.messages import ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from langgraph.prebuilt import tools_condition

from graph_chat import draw_png
from graph_chat.assistant import create_assistant_node, safe_tools, sensitive_tools
from graph_chat.state import State
from tools.flights_tools import fetch_user_flight_information
from tools.init_db import update_dates
from tools.tools_handler import create_tool_node_with_fallback, _print_event

'''
StateGraph(State)：画流程图的白纸
add_node：往图里加一个步骤 / 功能
add_edge：把步骤用箭头连起来，指定执行顺序
'''
#轻量级使用函数定义节点，只能传状态类State
def get_user_info(state: State):
    '''
      获取用户航班信息，更新state
    :param state:
    :return:
    '''
    return {'user_id': fetch_user_flight_information.invoke({})}


#定义一个流程图
builder = StateGraph(State)
# 新增fetch_user_info节点首先运行，助手开始就可以获取到乘客信息
builder.add_node('fetch_user_info',get_user_info)
builder.add_edge(START,'fetch_user_info')
#添加一个节点 自定义函数 或者 定义一个类（企业开发用）
builder.add_node('assistant',create_assistant_node())

#添加两个tools节点，该节点创建一个带有回退机制的工具节点
builder.add_node('safe_tools',create_tool_node_with_fallback(safe_tools))
builder.add_node('sensitive_tools',create_tool_node_with_fallback(sensitive_tools))

#定义边，边决定了控制流如何移动
#从起始点start到assistant节点添加一条边
builder.add_edge('fetch_user_info','assistant')
# 从"assistant" 节点根据条件判断添加到其他节点的边
# # 使用tools_condition 来决定哪些条件满足时跳转到哪些节点
# builder.add_conditional_edges(
#     'assistant',
#     tools_condition
# )

def route_conditional_tools (state: State ) ->str:
    '''
    根据状态判断下个路由的节点
    :param state:
    :return:
    '''
    next_node =  tools_condition(state)
    if next_node == END:
        return END

    aimessages = state['messages'][-1]
    tool_call =  aimessages.tool_calls[0]
    if tool_call['name'] in sensitive_tools:
        return 'sensitive_tools'
    return 'safe_tools'


builder.add_conditional_edges(
    'assistant',
    route_conditional_tools,
    ['safe_tools','sensitive_tools',END]
)


#从tools节点回到assistant节点添加一条边
builder.add_edge('safe_tools','assistant')
builder.add_edge('sensitive_tools','assistant')

#检查点让状态图可以持久化其状态
# 这个是整个状态图的完整内存
memory = MemorySaver()

#编译状态图，配置检查点为memory,配置检查点
graph = builder.compile(checkpointer=memory,interrupt_before=['sensitive_tools'])


draw_png.draw_graph(graph,'graph3.png')

session_id = str(uuid.uuid4())


config = {
    "configurable":{
        #passenger_id用户我们的航班工具获取用户的航班信息
        "passenger_id" : "3442 587242",
        #区分上下文
        "thread_id": session_id,
    }
}

_printed = set()


'''
问题  加入用户确认节点

1 State类添加user id
2. Assistant直接从State中获取user id
3. 修改Graph 添加一个用户信息节点

版本2
只对安全，修改数据进行确认，查询数据直接放行

1.工具区分敏感数据和简单安全工具
2.修改graph  把tool分成2个


版本3
将每个模块拆分成一个agent

'''

while True:
    question = input("用户：")
    if question.lower() in ['q','exit','quit']:
        print("exit")
        break
    else:
        events = graph.stream({
            'messages': ('user', question)
        },config,stream_mode='values')
        for event in events:
            _print_event(event,_printed)

        current_state = graph.get_state(config)
        if current_state.next:
            user_input = input("您是否确认上述操作，输入'y'继续，否则说明你请求的理由 \n")
            if user_input.lower() == 'y':
                events = graph.stream(None, config, stream_mode='values')
                for event in events:
                    _print_event(event, _printed)

            else:
                result = graph.stream(
                    {
                        "messages": [
                            ToolMessage(
                                tool_call_id=event["messages"][-1].tool_calls[0]["id"],
                                content=f"Tool调用被用户拒绝,原因:{user_input}"
                            )
                        ]
                    },config
                )
                for event in result:
                    _print_event(event, _printed)
