"""app/routes/skills.py — 大模型 Skill 投影与执行路由（/api/skills）。

三个端点：

* ``GET  /api/skills/openai.json`` —— 导出 OpenAI function-calling tools；
* ``GET  /api/skills/prompt.md``   —— 导出系统提示词；
* ``POST /api/skills/execute``     —— 执行一次 tool_call（服务端只跑核心算法）。

⚠️ 本模块**不接收也不保存**用户的大模型 API Key —— Key 由前端直连时自行持有。
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from app.routes.viz_docs import (
    EXECUTE_DESC,
    OK_EXECUTE,
    OK_PROMPT,
    OK_TOOLS,
    PROMPT_DESC,
    SKILLS_TAG,
    TOOLS_DESC,
)
from base_service import ServiceError, ValidationError
from utils.response import success
from viz.capabilities import CAPABILITIES, execute_capability, to_openai_tools, to_system_prompt

__all__ = ["ExecuteRequest", "router"]

router = APIRouter(prefix="/api/skills")


class ExecuteRequest(BaseModel):
    """一次 tool_call 的服务端执行请求。"""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "name": "render_chart",
                "arguments": {
                    "chart_type": "volcano",
                    "mode": "2d",
                    "data": {"log2FoldChange": [2.1], "padj": [0.001]},
                },
            }
        },
    )

    name: str = Field(
        min_length=1,
        description="能力名，取自 `data.tools[*].function.name`。",
        examples=["render_chart", "describe_dataset"],
    )
    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description="LLM 返回的 JSON 参数对象；服务端会按该能力的参数模型校验。",
        examples=[{"chart_type": "volcano", "data": {"log2FoldChange": [2.1], "padj": [0.001]}}],
    )


@router.get(
    "/openai.json",
    tags=[SKILLS_TAG],
    summary="导出 OpenAI function-calling tools",
    response_description="导出成功，data.tools 为 OpenAI tools 数组",
    description=TOOLS_DESC,
    responses={**OK_TOOLS},
)
def openai_tools_endpoint() -> Any:
    """返回 OpenAI tools 投影。"""
    return success({"tools": to_openai_tools()}, "ok")


@router.get(
    "/prompt.md",
    tags=[SKILLS_TAG],
    summary="导出系统提示词",
    response_description="导出成功，data.prompt 为系统提示词（markdown）",
    description=PROMPT_DESC,
    responses={**OK_PROMPT},
)
def prompt_endpoint() -> Any:
    """返回系统提示词。"""
    return success({"prompt": to_system_prompt()}, "ok")


@router.post(
    "/execute",
    tags=[SKILLS_TAG],
    summary="执行一次大模型 tool_call",
    response_description="执行成功，data.result 为该能力的返回值",
    description=EXECUTE_DESC,
    responses={**OK_EXECUTE},
)
def execute_endpoint(payload: ExecuteRequest) -> Any:
    """执行 tool_call。只接受注册表内的能力名，参数按 Pydantic 校验。"""
    try:
        result = execute_capability(payload.name, payload.arguments)
    except KeyError as exc:
        raise ValidationError(
            f"unknown capability: {payload.name!r}",
            detail={"name": payload.name, "available": sorted(CAPABILITIES)},
        ) from exc
    except ServiceError:
        raise
    except ValueError as exc:
        raise ValidationError(str(exc), detail={"capability": payload.name}) from exc
    except Exception as exc:  # pragma: no cover - 兜底为 500 信封
        raise ServiceError(f"capability {payload.name} failed: {exc}") from exc

    data = result.model_dump() if hasattr(result, "model_dump") else result
    return success({"name": payload.name, "result": data}, "executed")
