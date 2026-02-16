import json
from copy import deepcopy
import os
import random
import traceback
import time
from openai import OpenAI, RateLimitError
import sys
import logging
from collections import deque
from typing import List, Dict, Optional
logger = logging.getLogger(__name__)


class ChatMessages:
    def __init__(
        self,
        init_default_sys: bool = True,
        use_trim: bool = False,
        print_stats: bool = False,
        max_tokens: int = 128_000,
    ):
        """
        管理对话消息列表，支持 system、user、assistant 三种角色。
        支持添加消息、自动裁剪、基于 token 数量的删除等功能。
        """
        self.system_messages: List[Dict[str, str]] = []          # 系统消息列表（顺序固定，不会删除）
        self.dialogue_messages: deque[Dict[str, str]] = deque()  # 对话消息（user + assistant），使用 deque 方便从左侧删除

        if init_default_sys:
            self.add_system_message("You are a helpful assistant.")

        self.current_data_index: Optional[int] = None            # 记录当前正在处理的 user 消息在 dialogue_messages 中的索引
        self.use_trim = use_trim                                 # 是否启用自动裁剪模式
        self.print_stats_enabled = print_stats                   # 是否在操作后打印消息统计
        self.max_tokens = max_tokens                             # 最大允许的 token 数量（超过时自动删除早期消息）

    def add_system_message(self, content: str) -> None:
        """添加一条系统消息。系统消息会被永久保留，不会参与删除或裁剪。"""
        self.system_messages.append({"role": "system", "content": content})

    def add_assistant_message(self, content: str) -> None:
        """添加一条助手（assistant）回复消息到对话中"""
        self.dialogue_messages.append({"role": "assistant", "content": content})
        self._enforce_token_limit()  # 添加后自动检查并限制 token 数量

    def add_user_message(self, content: str) -> None:
        """添加一条用户消息到对话中，并更新 current_data_index 为最新用户消息"""
        self.dialogue_messages.append({"role": "user", "content": content})
        self.current_data_index = len(self.dialogue_messages) - 1
        self._enforce_token_limit()  # 添加后自动检查并限制 token 数量

    def update_current_data(self, content: str) -> None:
        """
        更新当前正在编辑的用户消息内容。
        如果 current_data_index 有效则更新，否则当作新增用户消息处理。
        """
        if self.current_data_index is not None and 0 <= self.current_data_index < len(self.dialogue_messages):
            self.dialogue_messages[self.current_data_index]["content"] = content
        else:
            self.add_user_message(content)

    def get_messages(self, max_messages: int = 20, max_len_per_msg: int = sys.maxsize) -> List[Dict[str, str]]:
        """
        获取完整消息列表（system + dialogue）。
        如果 use_trim 为 True，则返回裁剪后的副本（不修改原始数据）。
        """
        all_messages = self.system_messages + list(self.dialogue_messages)
        if not self.use_trim:
            self._print_stats()
            return all_messages

        # 生成裁剪后的副本
        trimmed = self._trim_messages(all_messages, max_messages, max_len_per_msg)
        self._print_stats(messages=trimmed)  # 显示裁剪后的统计
        return trimmed

    def _trim_messages(
        self,
        messages: List[Dict[str, str]],
        max_messages: int = 20,
        max_len_per_msg: int = sys.maxsize,
    ) -> List[Dict[str, str]]:
        """内部方法：生成一份裁剪后的消息副本，不修改原始数据"""
        # 保留所有系统消息
        system_msgs = [m for m in messages if m["role"] == "system"]

        # 取最近的非系统消息
        non_system_msgs = [m for m in messages if m["role"] != "system"][-max_messages:]

        def summarize_text(text: str, max_len: int) -> str:
            """简单摘要：当内容过长时保留头尾部分"""
            if len(text) <= max_len:
                return text
            half = max_len // 2
            return text[:half] + "\n[内容已摘要省略]\n" + text[-half:]

        # 处理过长的消息（只在副本中压缩）
        trimmed_non_system = []
        for msg in non_system_msgs:
            msg_copy = msg.copy()
            if isinstance(msg_copy["content"], str) and len(msg_copy["content"]) > max_len_per_msg:
                msg_copy["content"] = summarize_text(msg_copy["content"], max_len_per_msg)
            trimmed_non_system.append(msg_copy)

        return system_msgs + trimmed_non_system

    def delete_earliest_non_system(self) -> None:
        """删除最早的一条非系统消息（从 dialogue_messages 左侧弹出）"""
        if self.dialogue_messages:
            removed = self.dialogue_messages.popleft()
            logger.info(f"删除了最早的非系统消息：{removed['role']} （内容预览：{removed['content'][:50]}...）")

            # 调整 current_data_index
            if self.current_data_index is not None:
                self.current_data_index -= 1
                if self.current_data_index < 0:
                    self.current_data_index = None

    def _enforce_token_limit(self) -> None:
        """内部方法：当 token 数超过限制时，自动删除最早的非系统消息"""
        while self._count_tokens() > self.max_tokens:
            self.delete_earliest_non_system()

        self._print_stats()

    def _count_tokens(self) -> int:
        """
        近似计算 token 数量（使用字符串长度）。
        建议实际使用时替换为 tiktoken 等精确计算工具。
        """
        all_messages = self.system_messages + list(self.dialogue_messages)
        return sum(len(m["content"]) for m in all_messages)

    def _print_stats(self, messages: Optional[List[Dict[str, str]]] = None) -> None:
        """如果启用了统计打印，则输出当前消息数量统计"""
        if not self.print_stats_enabled:
            return

        msgs = messages or (self.system_messages + list(self.dialogue_messages))
        system_count = sum(1 for m in msgs if m["role"] == "system")
        user_count = sum(1 for m in msgs if m["role"] == "user")
        assistant_count = sum(1 for m in msgs if m["role"] == "assistant")
        total_count = len(msgs)
        approx_tokens = self._count_tokens()

        stats = (
            f"消息统计：\n"
            f"  系统消息：{system_count} 条\n"
            f"  用户消息：{user_count} 条\n"
            f"  助手消息：{assistant_count} 条\n"
            f"  总计消息：{total_count} 条\n"
            f"  约计 token：{approx_tokens}\n"
            f"{'-' * 40}"
        )
        logger.info(stats)
        print(stats)

class ChatMessages:
    def __init__(self, init_default_sys: bool = True, use_trim: bool = False, print_nums: bool = False):
        """
            # {"role": "system", "content": "You are a helpful assistant."},
            # {"role": "user", "content": "Knock knock."},
            # {"role": "assistant", "content": "Who's there?"}
        """
        self.messages = []
        if init_default_sys:
            self.add_sys_msg("You are a helpful assistant")

        self.currentDataIndex = None
        self.use_trim = use_trim  # 实例级开关
        self.print_nums = print_nums
        # self.fileMap : Dict[str, str] = {}

    # def set_file_map(self, path, content) -> None:
    #     normalized_path = Path(path).resolve().as_posix()
    #     self.fileMap.update({normalized_path: content})

    def updateCurrentData(self, messages):
        if self.currentDataIndex is not None:
            self.messages[self.currentDataIndex] = {"role": "user", "content": messages}
        else:
            self.currentDataIndex = len(self.messages)
            self.messages.append({"role": "user", "content": messages})

    def add_sys_msg(self, msg):
        self.messages.append({"role": "system", "content": msg})

    def add_assistant_msg(self, msg):
        self.messages.append({"role": "assistant", "content": msg})

    def add_user_msg(self, msg):
        self.messages.append({"role": "user", "content": msg})

    def if_print(self):
        if self.print_nums:
            # 统计各类消息数量
            system_count = sum(1 for msg in self.messages if msg["role"] == "system")
            user_count = sum(1 for msg in self.messages if msg["role"] == "user")
            assistant_count = sum(1 for msg in self.messages if msg["role"] == "assistant")
            total_count = len(self.messages)

            # 打印统计结果
            logger.info(f"消息数量统计:")
            logger.info(f"  系统消息: {system_count}条")
            logger.info(f"  用户消息: {user_count}条")
            logger.info(f"  助手消息: {assistant_count}条")
            logger.info(f"  合计消息: {total_count}条")
            logger.info("-" * 30)

            # 打印统计结果
            print(f"消息数量统计:")
            print(f"  系统消息: {system_count}条")
            print(f"  用户消息: {user_count}条")
            print(f"  助手消息: {assistant_count}条")
            print(f"  合计消息: {total_count}条")
            print("-" * 30)
            # input("-" * 30)
            return
        return

    def get_msg(self, max_messages: int = 20, max_len_per_msg: int = sys.maxsize, needFileMap=False):
        """
        获取消息。如果开启了裁剪开关，则自动返回裁剪后的消息。
        否则返回完整消息。
        """
        if not self.use_trim:
            self.if_print()
            return self.messages
        return self._trim(max_messages=max_messages, max_len_per_msg=max_len_per_msg)

    def _trim(self, max_messages: int = 20, max_len_per_msg: int = sys.maxsize):
        """
        内部裁剪逻辑（外部不直接调用）
        """
        new_msgs = []

        # 保留 system 消息
        for msg in self.messages:
            if msg["role"] == "system":
                new_msgs.append(msg)

        # 只保留最近 max_messages 条非 system 消息
        recent_msgs = [m for m in self.messages if m["role"] != "system"][-max_messages:]

        def summarize_text(text: str, max_len: int = 500):
            """简单摘要：取前后片段"""
            if len(text) <= max_len:
                return text
            return text[:max_len // 2] + "\n...\n" + text[-max_len // 2:]

        # 压缩过长消息
        # if max_len_per_msg is sys.maxsize :
        #     self.if_print()
        #     return new_msgs
        for msg in recent_msgs:
            msg_copy = msg.copy()
            if isinstance(msg_copy["content"], str) and len(msg_copy["content"]) > max_len_per_msg:
                msg_copy["content"] = summarize_text(msg_copy["content"], max_len_per_msg)
            new_msgs.append(msg_copy)
        self.messages = new_msgs
        self.if_print()
        return self.messages

    def delete_earliest(self, max_tokens: int = 128_000):
        """
        删除最早的非 system 消息，直到总 token 数 <= max_tokens。
        保证不删除任何 system 消息，且正确调整 currentDataIndex。
        """

        def count_tokens(msgs):
            # 这里用 len(msg["content"]) 简单模拟，可以换成 tiktoken
            return sum(len(m["content"]) for m in msgs)

        while count_tokens(self.messages) > max_tokens:
            # 找到最早的非 system 消息
            deletable_indices = [i for i, msg in enumerate(self.messages) if msg["role"] != "system"]
            if not deletable_indices:
                logger.info("没有可删除的非 system 消息。")
                break

            idx_to_remove = deletable_indices[0]

            # 删除该消息
            removed_msg = self.messages.pop(idx_to_remove)

            # 调整 currentDataIndex
            if self.currentDataIndex is not None:
                if self.currentDataIndex == idx_to_remove:
                    # 当前索引被删 -> 重置
                    self.currentDataIndex = None
                elif self.currentDataIndex > idx_to_remove:
                    # 删除的在 currentDataIndex 前面 -> 向前移一格
                    self.currentDataIndex -= 1

            logger.info(f"delete_earliest: 删除了最早的非 system 消息: {removed_msg['role'][:10]}...")

        self.if_print()


class ChatGPT:
    def __init__(
        self,
        openai_api_key: str,
        base_url: str,
        headers: str,
        model_type: str,
        proxy: str = None,          # ← 新增：通过参数传入代理（可选）
        max_try_times: int = 3,
        temperature: float = 0.0,
        timeout: int = 600
    ) -> None:
        self.temperature = temperature
        self.max_try_times = max_try_times
        self.model_type = model_type
        self.timeout = timeout
        self.costs = {
            "completion_tokens": 0,
            "prompt_tokens": 0,
            "total_tokens": 0
        }

        # 初始化阶段调用私有函数来处理代理（如果传入）
        if proxy:
            self._setup_proxy(proxy)

        # 创建 OpenAI 客户端（使用传入的参数）
        self.llm = self._create_openai_client(openai_api_key, base_url, headers, timeout)

    def _setup_proxy(self, proxy: str) -> None:
        """私有函数：在初始化阶段设置 HTTP/HTTPS 代理环境变量"""
        # 可选：保存原始值以便后续恢复（避免全局污染）
        self._original_http_proxy = os.environ.get("HTTP_PROXY")
        self._original_https_proxy = os.environ.get("HTTPS_PROXY")

        os.environ["HTTP_PROXY"] = proxy
        os.environ["HTTPS_PROXY"] = proxy

    def _create_openai_client(self, openai_api_key: str, base_url: str, headers: str, timeout: int):
        """私有函数：创建并配置 OpenAI 客户端"""
        return OpenAI(
            api_key=openai_api_key,
            base_url=None if base_url == "" else base_url,
            default_headers=None if headers == "" else headers,
            timeout=timeout,
            max_retries=5
        )


    def update_tokens_usage(self, usage):
        self.costs["completion_tokens"] += usage.completion_tokens
        self.costs["prompt_tokens"] += usage.prompt_tokens
        self.costs["total_tokens"] += usage.total_tokens

    def get_tokens_usage(self):
        return deepcopy(self.costs)

    def reset_tokens_usage(self):
        self.costs = {
            "completion_tokens": 0,
            "prompt_tokens": 0,
            "total_tokens": 0
        }

    def simple_query(self, query, sys_prompt="You are a helpful assistant", **options):
        """

        Args:
            query:
            sys_prompt:
            **options:
                response_format

        Returns:

        """
        tries = 0
        rst = None
        while tries < self.max_try_times:
            try:
                if "response_format" in options.keys():
                    completion = self.llm.beta.chat.completions.parse(
                        model=self.model_type,
                        messages=[
                            {"role": "system",
                             "content": sys_prompt},
                            {"role": "user", "content": query}
                        ],
                        timeout=self.timeout,
                        response_format=options["response_format"]
                    )
                    rst = completion.choices[0].message.parsed
                else:
                    completion = self.llm.chat.completions.create(
                        model=self.model_type,
                        timeout=self.timeout,
                        messages=[
                            {"role": "system",
                             "content": sys_prompt},
                            {"role": "user", "content": query}
                        ]
                    )
                    rst = completion.choices[0].message.content
                self.update_tokens_usage(completion.usage)
                break
            except RateLimitError as e:
                print(f"Exception Name: {type(e).__name__}")
                print(f"Exception Message: {e}")
                time.sleep(random.choice([1, 2, 4, 8, 10, 15, 20, 30]))
            except Exception as e:
                print(f"Exception Name: {type(e).__name__}")
                print(f"Exception Message: {e}")
                print(traceback.format_exc())
                tries += 1
        return rst

    def raw_query_str(self, messages, stream = False,**options):
        """
        Always return string
        :param messages:
        :param options:
        :return:
        """
        tries = 0
        rst = None
        while tries < self.max_try_times: #max_try_times = 3
            try:
                if "response_format" in options.keys() and not stream:
                    # 结构化输出 + 非流式：使用 parse()，天然支持 usage
                    completion = self.llm.beta.chat.completions.parse(
                        model=self.model_type,
                        messages=messages,
                        timeout=self.timeout,
                        response_format=options["response_format"],
                    )
                    parsed = completion.choices[0].message.parsed
                    self.update_tokens_usage(completion.usage)  # 直接更新 usage（非 stream 时一定有）
                    if parsed is not None:
                        rst = parsed.json()
                    else:
                        rst = None
                else:
                    full_content = ""
                    usage = None  # 用于保存 usage（无论 stream 与否）
                    # 准备 create 参数
                    create_kwargs = {
                        "model": self.model_type,
                        "timeout": self.timeout,
                        "messages": messages,
                        "stream": stream,
                    }
                    # 如果是 stream=True，添加 include_usage 以在最后一个 chunk 获取 usage
                    if stream:
                        create_kwargs["stream_options"] = {"include_usage": True}

                    completion = self.llm.chat.completions.create(**create_kwargs)

                    if stream:
                        # 流式：迭代 chunk
                        for chunk in completion:
                            if chunk.choices and chunk.choices[0].delta.content is not None:
                                delta_content = chunk.choices[0].delta.content
                                full_content += delta_content
                                print(delta_content, end="", flush=True)  # 实时显示（可替换为 yield/SSE 等）
                            # 检查并保存 usage（出现在最后一个 chunk）
                            if chunk.usage is not None:
                                usage = chunk.usage

                        rst = full_content.strip()  # 最终完整文本（去除多余空格）
                    else:
                        # 非流式：一次性获取
                        rst = completion.choices[0].message.content
                        usage = completion.usage

                    # 统一更新 token usage（如果获取到了）
                    if usage:
                        self.update_tokens_usage(usage)
                    else:
                        print("Warning: No usage info available for this call")

                break
            except RateLimitError as e:
                print(f"Exception Name: {type(e).__name__}")
                print(f"Exception Message: {e}")
                traceback.print_exc()
                import time
                time.sleep(random.choice([1, 2, 4, 8, 10, 15, 20, 30]))
            except Exception as e:
                traceback.print_exc() #tracking the call stack to get further information
                print(f"Exception Name: {type(e).__name__}")
                print(f"Exception Message: {e}")
                tries += 1

                """record token usage"""
                current_token_usage = self.get_tokens_usage()
                print(f"Token usage:\n{json.dumps(current_token_usage, indent=4)}")
                print(f"Token usage:\n{json.dumps(current_token_usage, indent=4)}")
                tries += 1

        return rst

    def raw_query_obj(self, messages, **options):
        """
        return basemodel obj or str obj
        :param messages:
        :param options:
        :return:
        """
        tries = 0
        while tries < self.max_try_times:
            try:
                if "response_format" in options.keys():
                    completion = self.llm.beta.chat.completions.parse(
                        model=self.model_type,
                        messages=messages,
                        timeout=self.timeout,
                        response_format=options["response_format"]
                    )
                    rst = completion.choices[0].message.parsed
                else:
                    completion = self.llm.chat.completions.create(
                        model=self.model_type,
                        timeout=self.timeout,
                        messages=messages,
                    )
                    rst = completion.choices[0].message.content
                if rst is None:
                    tries += 1
                    logger.error("===========Response is None, Retrying...========================")
                    time.sleep(random.choice([1, 2, 4, 8, 10, 15, 20, 30]))
                else:
                    self.update_tokens_usage(completion.usage)
                    break
            except RateLimitError as e:
                print(f"Exception Name: {type(e).__name__}")
                print(f"Exception Message: {e}")
                time.sleep(random.choice([1, 2, 4, 8, 10, 15, 20, 30]))
            except Exception as e:
                print(f"Exception Name: {type(e).__name__}")
                print(f"Exception Message: {e}")
                traceback.print_exc()
        return rst

    def raw_query_str_stream(self, messages, **options):
        """
        Always return string
        :param messages:
        :param options:
        :return:
        """
        tries = 0
        rst = None
        while tries < self.max_try_times:
            try:
                if "response_format" in options.keys():
                    completion = self.llm.beta.chat.completions.parse(
                        model=self.model_type,
                        messages=messages,
                        timeout=self.timeout,
                        response_format=options["response_format"],
                    )
                    parsed = completion.choices[0].message.parsed
                    if parsed is not None:
                        rst = parsed.json()
                    else:
                        rst = None
                    self.update_tokens_usage(completion.usage)
                else:
                    completion = self.llm.chat.completions.create(
                        model=self.model_type,
                        timeout=self.timeout,
                        messages=messages,
                        stream = True
                    )
                    for chunk in completion:
                        # 处理内容
                        if chunk.choices:  # 最后的 usage 数据块中 choices 可能为空
                            content = chunk.choices[0].delta.content
                            if content:
                                print(content, end="", flush=True)
                                rst += content
                                print(rst)

                        # 处理 Token 统计（通常在最后一个数据块返回）
                        if chunk.usage:
                            self.update_tokens_usage(chunk.usage)
                break
            except RateLimitError as e:
                print(f"Exception Name: {type(e).__name__}")
                print(f"Exception Message: {e}")
                traceback.print_exc()
                import time
                time.sleep(random.choice([1, 2, 4, 8, 10, 15, 20, 30]))
            except Exception as e:
                traceback.print_exc()
                print(f"Exception Name: {type(e).__name__}")
                print(f"Exception Message: {e}")
                tries += 1

        return rst

    def test(self, response_format):
        print(self.model_type)
        completion = self.llm.beta.chat.completions.parse(
            # model="gpt-4o-2024-08-06",
            model = "gpt-5.1-2025-11-13",
            messages=[
                {"role": "system",
                 "content": "You are a helpful math tutor. Guide the user through the solution step by step."},
                {"role": "user", "content": "how can I solve 8x + 7 = -23"}
            ],
            response_format=response_format,
        )




