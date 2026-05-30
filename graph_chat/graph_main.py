import uuid

from langgraph.checkpoint.memory import MemorySaver
from langgraph.constants import START
from langgraph.graph import StateGraph
from langgraph.prebuilt import tools_condition
from graph_chat.assistant import create_assistant_node, part_tools
from graph_chat.state import State
from tools.init_db import update_dates
from tools.tools_handler import create_tool_node_with_fallback, _print_event

'''
StateGraph(State)：画流程图的白纸
add_node：往图里加一个步骤 / 功能
add_edge：把步骤用箭头连起来，指定执行顺序
'''
#定义一个流程图
builder = StateGraph(State)
#添加一个节点 自定义函数 或者 定义一个类（企业开发用）
builder.add_node('assistant',create_assistant_node())
#添加一个tools节点，该节点创建一个带有回退机制的工具节点
builder.add_node('tools',create_tool_node_with_fallback(part_tools))

#定义边，边决定了控制流如何移动
#从起始点start到assistant节点添加一条边
builder.add_edge(START,'assistant')
# 从"assistant" 节点根据条件判断添加到其他节点的边
# 使用tools_condition 来决定哪些条件满足时跳转到哪些节点
builder.add_conditional_edges(
    'assistant',
    tools_condition
)

#从tools节点回到assistant节点添加一条边
builder.add_edge('tools','assistant')

#检查点让状态图可以持久化其状态
# 这个是整个状态图的完整内存
memory = MemorySaver()

#编译状态图，配置检查点为memory
graph = builder.compile(checkpointer=memory)


#draw_png.draw_graph(graph,'graph1.png')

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
