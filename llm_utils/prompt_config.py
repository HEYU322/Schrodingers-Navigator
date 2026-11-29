"""Small, explicit prompt settings; contains no endpoints or credentials."""
import os

from llm_utils.nav_prompt import CHAINON_PROMPT, GPT4V_PROMPT


# Application defaults; explicit environment values take precedence.
DEFAULT_LLM_VLM_CONFIG = {
    "NAV_TEXT_MODEL": "qwen3.6-35b-a3b",
    "NAV_VISION_MODEL": "qwen3.6-35b-a3b",
    "NAV_TEXT_THINKING": "0",
    "NAV_VISION_THINKING": "0",
    "NAV_SEND_THINKING_CONFIG": "1",
}


def config_value(name, env=None):
    env = os.environ if env is None else env
    return env.get(name, DEFAULT_LLM_VLM_CONFIG[name])


def _boolean(env, name, default):
    value = env.get(name)
    if value is None:
        return default
    if value.lower() in {"1", "true", "yes"}:
        return True
    if value.lower() in {"0", "false", "no"}:
        return False
    raise ValueError(f"{name} must be 0/1 (or true/false, yes/no).")


def thinking_value(vision=False, env=None):
    env = os.environ if env is None else env
    name = "NAV_VISION_THINKING" if vision else "NAV_TEXT_THINKING"
    default = DEFAULT_LLM_VLM_CONFIG[name] == "1"
    # Explicit settings always send a boolean, even if the send-config flag is disabled.
    if name in env:
        return _boolean(env, name, default)
    if not _boolean(env, "NAV_SEND_THINKING_CONFIG", DEFAULT_LLM_VLM_CONFIG["NAV_SEND_THINKING_CONFIG"] == "1"):
        return None  # server default, NEVER represented as thinking=False
    return default


def resolved_prompt_config(env=None):
    env = os.environ if env is None else env
    return dict(chainon_prompt=CHAINON_PROMPT, gpt4v_prompt=GPT4V_PROMPT,
                text_thinking=thinking_value(False, env),
                vision_thinking=thinking_value(True, env))


def chainon_prompt():
    return CHAINON_PROMPT


def gpt4v_prompt():
    return GPT4V_PROMPT


def normalize_action(action):
    """Shared parser boundary normalization; Approach keeps baseline semantics."""
    return {"Move Forward": "Move_Forward", "Turn Left": "Turn_Left",
            "Turn Right": "Turn_Right", "Turn Around": "Turn_Around"}.get(action, action)


def parse_direction(raw_answer, image_count):
    """Read the final judgement, never a direction mentioned in its reasoning."""
    import re
    text = re.sub(r"\*+", "", raw_answer).strip()
    if re.search(r"Judgement\s*:", text, re.I):
        text = re.split(r"Judgement\s*:", text, flags=re.I)[-1].strip()
    match = re.fullmatch(r"(?:Direction\s+)?(1|3|5|7|9|11)\s*[.!]?", text, re.I)
    if match and int(match[1]) < image_count:
        return int(match[1])
    return None
