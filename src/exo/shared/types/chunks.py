from enum import Enum
from typing import TYPE_CHECKING, Any

from exo.utils.pydantic_ext import TaggedModel

from .api import FinishReason
from .models import ModelId

if TYPE_CHECKING:
    from exo.master.tool_parsers import ToolCall


class ChunkType(str, Enum):
    Token = "Token"
    Image = "Image"


class BaseChunk(TaggedModel):
    idx: int
    model: ModelId


class TokenChunk(BaseChunk):
    text: str
    token_id: int
    finish_reason: FinishReason | None = None
    tool_calls: list["ToolCall"] | None = None


class ImageChunk(BaseChunk):
    data: bytes


GenerationChunk = TokenChunk | ImageChunk
