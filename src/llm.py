"""Thin wrapper around the Groq chat API so the rest of the code doesn't care which LLM we use."""
from functools import lru_cache

from groq import BadRequestError, Groq

from src import config


@lru_cache(maxsize=1)
def _client():
    if not config.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY missing - copy .env.example to .env and add your key.")
    return Groq(api_key=config.GROQ_API_KEY)


def chat(system, user, temperature=0.0):
    # gpt-oss sometimes writes its reasoning instead of the answer and Groq rejects it with a 400
    # (output_parse_failed). It repeats at temperature 0, so retry with a little randomness.
    for attempt in range(3):
        try:
            resp = _client().chat.completions.create(
                model=config.LLM_MODEL,
                temperature=temperature + 0.3 * attempt,   # 0 = deterministic, which makes evaluation repeatable
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            )
            return resp.choices[0].message.content.strip()
        except BadRequestError:
            if attempt == 2:
                raise
