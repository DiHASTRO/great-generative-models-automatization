"""Тот же Extraction через Pydantic AI (NativeOutput + ModelRetry)."""
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.output import NativeOutput
from pydantic_ai.providers.deepseek import DeepSeekProvider

from src.config import DEEPSEEK_API_KEY
from src.schema import ExtractionResult

_SYSTEM = (
    "Ты — аналитик отзывов. Извлеки аспекты (темы) из отзыва и заполни структуру. "
    "name — короткое каноничное название темы; quote — точная цитата; "
    "confidence — уверенность 0..1; aspect_count = len(aspects); "
    "language — язык отзыва; overall_tone — общая тональность; "
    "contains_complaint — есть ли явная жалоба или негатив; "
    "notes — короткий комментарий или null."
)

model = OpenAIResponsesModel(
    "deepseek-v4-pro",
    provider=DeepSeekProvider(api_key=DEEPSEEK_API_KEY),
)

agent = Agent(
    model,
    output_type=NativeOutput(ExtractionResult),
    system_prompt=_SYSTEM,
    retries=2,
)


@agent.output_validator
def validate_business_rules(
    ctx: RunContext, result: ExtractionResult
) -> ExtractionResult:
    """Дополнительные бизнес-правила поверх Pydantic-валидации."""
    if result.overall_tone == "negative" and not result.contains_complaint:
        raise ModelRetry(
            "overall_tone=negative, но contains_complaint=False. "
            "Если тон отрицательный, contains_complaint должен быть True."
        )
    if result.overall_tone == "positive" and result.contains_complaint:
        raise ModelRetry(
            "overall_tone=positive, но contains_complaint=True. "
            "Если тон положительный, contains_complaint должен быть False."
        )
    return result


def extract_with_pydantic_ai(review_text: str) -> ExtractionResult:
    result = agent.run_sync(f"Отзыв:\n{review_text}\n\nВерни JSON по схеме.")
    return result.output


# async обёртка, потому что в ноутбуке иначе не работает
async def extract_with_pydantic_ai_async(review_text: str) -> ExtractionResult:
    result = await agent.run(f"Отзыв:\n{review_text}\n\nВерни JSON по схеме.")
    return result.output
