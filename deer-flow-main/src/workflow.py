# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

import logging

from src.config.configuration import get_recursion_limit
from src.graph import build_graph
from src.graph.utils import build_clarified_topic_from_history

# 全局日志配置：默认 INFO；如需更详细的执行轨迹可在运行时打开 debug
logging.basicConfig(
    level=logging.INFO,  # Default level is INFO
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)


def enable_debug_logging():
    """Enable debug level logging for more detailed execution information."""
    logging.getLogger("src").setLevel(logging.DEBUG)


logger = logging.getLogger(__name__)

# 构建工作流（无内存持久化版本）。具体节点/边在 src/graph/builder.py 定义，
# 这里得到已编译的 LangGraph 图实例，供后续以流式方式执行。
graph = build_graph()


async def run_agent_workflow_async(
    user_input: str,
    debug: bool = False,
    max_plan_iterations: int = 1,
    max_step_num: int = 3,
    enable_background_investigation: bool = True,
    enable_clarification: bool | None = None,
    max_clarification_rounds: int | None = None,
    initial_state: dict | None = None,
):
    """Run the agent workflow asynchronously with the given user input.

    Args:
        user_input: The user's query or request
        debug: If True, enables debug level logging
        max_plan_iterations: Maximum number of plan iterations
        max_step_num: Maximum number of steps in a plan
        enable_background_investigation: If True, performs web search before planning to enhance context
        enable_clarification: If None, use default from State class (False); if True/False, override
        max_clarification_rounds: Maximum number of clarification rounds allowed
        initial_state: Initial state to use (for recursive calls during clarification)，这个参数用于递归调用时复用澄清上下文，如果没有澄清，而是直接第一次调用，这个参数是NONE

    Returns:
        The final state after the workflow completes
    """
    # 基础校验：用户输入不能为空
    if not user_input:
        raise ValueError("Input could not be empty")

    # 可选：开启更详细的调试日志
    if debug:
        enable_debug_logging()

    logger.info(f"Starting async workflow with user input: {user_input}")

    # 使用调用方提供的 initial_state（复用澄清上下文），
    # 否则基于 user_input 构造最小可运行的初始状态。
    if initial_state is None:
        initial_state = {
            # Runtime Variables
            # 将用户 query 注入对话消息，供各节点（coordinator/planner/researcher）读取
            "messages": [{"role": "user", "content": user_input}],
            "auto_accepted_plan": True,
            "enable_background_investigation": enable_background_investigation,
        }
        # 统一的主题字段，便于 planner / background_investigator 使用
        initial_state["research_topic"] = user_input
        initial_state["clarified_research_topic"] = user_input

        # 仅当显式指定时才写入澄清相关参数；否则沿用 State 默认（不澄清）
        if enable_clarification is not None:
            initial_state["enable_clarification"] = enable_clarification

        if max_clarification_rounds is not None:
            initial_state["max_clarification_rounds"] = max_clarification_rounds

    # LangGraph 运行时配置：递归最大次数限制 + MCP 工具注入
    config = {
        "configurable": {
            "thread_id": "default",
            "max_plan_iterations": max_plan_iterations,
            "max_step_num": max_step_num,
            "mcp_settings": {
                "servers": {
                    "mcp-github-trending": {
                        "transport": "stdio",
                        "command": "uvx",
                        "args": ["mcp-github-trending"],
                        "enabled_tools": ["get_github_trending_repositories"],
                        # 仅注入给 researcher 智能体，用于研究环节
                        "add_to_agents": ["researcher"],
                    }
                }
                
            },
        },
        # LangGraph 递归步数上限（防止工具反复调用导致死循环）
        "recursion_limit": get_recursion_limit(default=100),
    }
    # 控制流式打印，避免重复输出相同消息
    last_message_cnt = 0
    final_state = None
    # 以流式方式执行工作流：每次状态更新都会 yield 出一个值
    async for s in graph.astream(
        input=initial_state, config=config, stream_mode="values"
    ):
        try:
            final_state = s
            if isinstance(s, dict) and "messages" in s:
                if len(s["messages"]) <= last_message_cnt:
                    continue
                last_message_cnt = len(s["messages"])
                message = s["messages"][-1]
                if isinstance(message, tuple):
                    print(message)
                else:
                    message.pretty_print()
            else:
                print(f"Output: {s}")
        except Exception as e:
            logger.error(f"Error processing stream output: {e}")
            print(f"Error processing output: {str(e)}")

    # 流完成后：如启用了澄清并仍需澄清，则进入交互式澄清回路（命令行环境下可用）。
    if final_state and isinstance(final_state, dict):
        from src.graph.nodes import needs_clarification

        if needs_clarification(final_state):
            # Wait for user input
            print()
            clarification_rounds = final_state.get("clarification_rounds", 0)
            max_clarification_rounds = final_state.get("max_clarification_rounds", 3)
            user_response = input(
                f"Your response ({clarification_rounds}/{max_clarification_rounds}): "
            ).strip()

            if not user_response:
                logger.warning("Empty response, ending clarification")
                return final_state

            # 继续执行：把用户澄清的回复追加到 messages，并保留澄清上下文关键字段
            current_state = final_state.copy()
            current_state["messages"] = final_state["messages"] + [
                {"role": "user", "content": user_response}
            ]
            for key in (
                "clarification_history",
                "clarification_rounds",
                "clarified_research_topic",
                "research_topic",
                "locale",
                "enable_clarification",
                "max_clarification_rounds",
            ):
                if key in final_state:
                    current_state[key] = final_state[key]

            return await run_agent_workflow_async(
                user_input=user_response,
                max_plan_iterations=max_plan_iterations,
                max_step_num=max_step_num,
                enable_background_investigation=enable_background_investigation,
                enable_clarification=enable_clarification,
                max_clarification_rounds=max_clarification_rounds,
                initial_state=current_state,
            )

    logger.info("Async workflow completed successfully")


if __name__ == "__main__":
    print(graph.get_graph(xray=True).draw_mermaid())
