from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class AspectRaw(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=2, max_length=50)
    quote: str = Field(min_length=3, max_length=500)
    confidence: float = Field(ge=0.0, le=1.0)


class ExtractionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    aspects: List[AspectRaw]
    aspect_count: int = Field(ge=0, le=20)
    language: Literal["ru", "en", "other"]
    overall_tone: Literal["positive", "negative", "neutral", "mixed"]
    contains_complaint: bool
    notes: Optional[str] = Field(default=None, max_length=200)

    @field_validator("aspects")
    @classmethod
    def aspects_unique_by_name(cls, v: List[AspectRaw]) -> List[AspectRaw]:
        names = [a.name.lower().strip() for a in v]
        if len(names) != len(set(names)):
            raise ValueError("Названия аспектов не должны повторяться")
        return v

    @model_validator(mode="after")
    def aspect_count_matches(self) -> "ExtractionResult":
        if self.aspect_count != len(self.aspects):
            raise ValueError(
                f"aspect_count={self.aspect_count} != len(aspects)={len(self.aspects)}"
            )
        return self
