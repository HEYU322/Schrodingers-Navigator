"""Text and vision requests to a configurable chat-completions endpoint."""

import base64
import json
import os
from mimetypes import guess_type
from pathlib import Path
from llm_utils.prompt_config import config_value, thinking_value

import cv2
import numpy as np
import requests


_API_KEY_FILE = Path(__file__).resolve().parents[1] / "api.key"


def _get_api_key():
    key = os.getenv("NAV_API_KEY") or os.getenv("INF_API_KEY")
    if not key and _API_KEY_FILE.is_file():
        key = _API_KEY_FILE.read_text(encoding="utf-8").strip()
    return key


def local_image_to_data_url(image):
    if isinstance(image, str):
        mime_type, _ = guess_type(image)
        with open(image, "rb") as image_file:
            encoded = base64.b64encode(image_file.read()).decode("utf-8")
        return f"data:{mime_type or 'image/jpeg'};base64,{encoded}"
    if isinstance(image, np.ndarray):
        ok, encoded = cv2.imencode(".jpg", image)
        if not ok:
            raise ValueError("Could not encode the input image.")
        return "data:image/jpeg;base64," + base64.b64encode(encoded).decode("utf-8")
    raise TypeError("image must be a file path or a NumPy array")


def _filter_thinking_content(content):
    if "</think>" in content:
        return content.rsplit("</think>", 1)[-1].strip()
    return content.strip()


def _chat_response(messages, *, vision=False, response_format=None):
    base_url = os.getenv("NAV_API_BASE_URL", "").rstrip("/")
    api_key = _get_api_key()
    model = config_value("NAV_VISION_MODEL" if vision else "NAV_TEXT_MODEL")
    if not base_url or not api_key or not model:
        raise ValueError(
            "Set NAV_API_BASE_URL, NAV_TEXT_MODEL and NAV_VISION_MODEL. "
            "Provide the API key via NAV_API_KEY, INF_API_KEY, "
            "or the repository-root api.key file before calling the model."
        )
    data = {
        "model": model,
        "messages": messages,
        "stream": False,
        "max_tokens": 2048,
        "temperature": 0.0,
        "top_p": 1.0,
    }
    thinking = thinking_value(vision)
    if thinking is not None:
        data["chat_template_kwargs"] = {"enable_thinking": thinking}
    if response_format is not None:
        data["response_format"] = response_format
    response = requests.post(
        f"{base_url}/chat/completions",
        headers={"Accept": "application/json", "Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"},
        data=json.dumps(data),
        timeout=float(os.getenv("NAV_API_TIMEOUT", "120")) or None,
        verify=os.getenv("NAV_API_VERIFY_TLS", "1").lower() not in {"0", "false", "no"},
    )
    response.raise_for_status()
    body = response.json()
    content = body["choices"][0]["message"]["content"]
    if not isinstance(content, str):
        raise ValueError("The model response did not contain text content.")
    return _filter_thinking_content(content)



def gptv_response(text_prompt, image_prompt, system_prompt=""):
    return _chat_response([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": [
            {"type": "text", "text": text_prompt},
            {"type": "image_url", "image_url": {"url": local_image_to_data_url(image_prompt)}},
        ]},
    ], vision=True)


def gpt_response(text_prompt, system_prompt="", response_format=None):
    return _chat_response([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": text_prompt},
    ], response_format=response_format)
