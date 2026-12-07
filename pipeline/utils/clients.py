# Copyright 2026 Google LLC

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     https://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import base64
import os
from pathlib import Path
from typing import Any, List, Optional, Union

import numpy as np
from openai import OpenAI, ChatCompletion
from PIL import Image

from anthropic import AnthropicVertex


class GPT_Client:
    def __init__(self, model_name: str = "gpt-3.5-turbo") -> None:
        self.model_name = model_name

    def chat(self, messages, json_mode: bool = False, temperature: float = 0.0) -> tuple[str, ChatCompletion]:
        """
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "hi"},
        ])
        """
        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", ""), base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
        chat_completion = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            response_format={"type": "json_object"} if json_mode else None,
            temperature=temperature,
        )
        response = chat_completion.choices[0].message.content
        return response, chat_completion

    def one_step_chat(
        self, text, system_msg: str = None, json_mode=False, temperature: float = 0.0
    ) -> tuple[str, ChatCompletion]:
        messages = []
        if system_msg is not None:
            messages.append({"role": "system", "content": system_msg})
        messages.append({"role": "user", "content": text})
        return self.chat(messages, json_mode=json_mode, temperature=temperature)

class GPT4V_Client:
    def __init__(self, model_name: str = "gpt-4o", max_tokens: int = 4096):
        self.model_name = model_name
        self.max_tokens = max_tokens

    def encode_image(self, image: Union[str, Path, Image.Image, np.ndarray]) -> str:
        if isinstance(image, (str, Path)):
            with open(image, "rb") as f:
                return base64.b64encode(f.read()).decode("utf-8")
        if isinstance(image, Image.Image):
            import io

            buf = io.BytesIO()
            image.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("utf-8")
        if isinstance(image, np.ndarray):
            return base64.b64encode(image.tobytes()).decode("utf-8")
        raise TypeError(f"Unsupported image type: {type(image)}")

    def one_step_chat(
        self,
        text,
        image: Union[Image.Image, np.ndarray, str, Path],
        system_msg: Optional[str] = None,
    ):
        b64 = self.encode_image(image)
        messages = []
        if system_msg is not None:
            messages.append({"role": "system", "content": system_msg})
        messages += [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": text},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    },
                ],
            }
        ]
        self.client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY", ""),
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        )
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content, response

    def one_step_chat_images(
        self,
        text: str,
        image_paths: List[Union[str, Path]],
        system_msg: Optional[str] = None,
        temperature: float = 0.7,
    ) -> tuple[str, Any]:
        """One user turn: text plus multiple images (PNG/JPEG paths), in order."""
        content: list[dict[str, Any]] = [{"type": "text", "text": text}]
        for p in image_paths:
            path = Path(p)
            b64 = base64.b64encode(path.read_bytes()).decode("utf-8")
            suf = path.suffix.lower()
            mime = "image/png" if suf == ".png" else "image/jpeg"
            content.append(
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
            )
        messages: list[dict[str, Any]] = []
        if system_msg is not None:
            messages.append({"role": "system", "content": system_msg})
        messages.append({"role": "user", "content": content})
        self.client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY", ""),
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        )
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=temperature,
        )
        return response.choices[0].message.content, response

class GPT5V_Client:
    def __init__(self, model_name: str = "gpt-5-nano", max_tokens: int = 4096):
        self.model_name = model_name
        self.max_tokens = max_tokens

    def encode_image(self, image: Union[str, Path, Image.Image, np.ndarray]) -> str:
        if isinstance(image, (str, Path)):
            with open(image, "rb") as f:
                return base64.b64encode(f.read()).decode("utf-8")
        if isinstance(image, Image.Image):
            import io

            buf = io.BytesIO()
            image.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("utf-8")
        if isinstance(image, np.ndarray):
            return base64.b64encode(image.tobytes()).decode("utf-8")
        raise TypeError(f"Unsupported image type: {type(image)}")

    def one_step_chat(
        self,
        text,
        image: Union[Image.Image, np.ndarray, str, Path],
        system_msg: Optional[str] = None,
    ):
        b64 = self.encode_image(image)
        messages = []
        if system_msg is not None:
            messages.append({"role": "system", "content": system_msg})
        messages += [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": text},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    },
                ],
            }
        ]
        self.client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY", ""),
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        )
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content, response

    def one_step_chat_images(
        self,
        text: str,
        image_paths: List[Union[str, Path]],
        system_msg: Optional[str] = None,
        temperature: float = 0.7,
    ) -> tuple[str, Any]:
        """One user turn: text plus multiple images (PNG/JPEG paths), in order."""
        content: list[dict[str, Any]] = [{"type": "text", "text": text}]
        for p in image_paths:
            path = Path(p)
            b64 = base64.b64encode(path.read_bytes()).decode("utf-8")
            suf = path.suffix.lower()
            mime = "image/png" if suf == ".png" else "image/jpeg"
            content.append(
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
            )
        messages: list[dict[str, Any]] = []
        if system_msg is not None:
            messages.append({"role": "system", "content": system_msg})
        messages.append({"role": "user", "content": content})
        self.client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY", ""),
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        )
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=temperature,
        )
        return response.choices[0].message.content, response

class GPT5_4V_Client:
    def __init__(self, model_name: str = "gpt-5.4-mini", max_tokens: int = 4096):
        self.model_name = model_name
        self.max_tokens = max_tokens

    def encode_image(self, image: Union[str, Path, Image.Image, np.ndarray]) -> str:
        if isinstance(image, (str, Path)):
            with open(image, "rb") as f:
                return base64.b64encode(f.read()).decode("utf-8")
        if isinstance(image, Image.Image):
            import io

            buf = io.BytesIO()
            image.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("utf-8")
        if isinstance(image, np.ndarray):
            return base64.b64encode(image.tobytes()).decode("utf-8")
        raise TypeError(f"Unsupported image type: {type(image)}")

    def one_step_chat(
        self,
        text,
        image: Union[Image.Image, np.ndarray, str, Path],
        system_msg: Optional[str] = None,
    ):
        b64 = self.encode_image(image)
        messages = []
        if system_msg is not None:
            messages.append({"role": "system", "content": system_msg})
        messages += [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": text},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    },
                ],
            }
        ]
        self.client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY", ""),
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        )
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content, response

    def one_step_chat_images(
        self,
        text: str,
        image_paths: List[Union[str, Path]],
        system_msg: Optional[str] = None,
        temperature: float = 0.7,
    ) -> tuple[str, Any]:
        """One user turn: text plus multiple images (PNG/JPEG paths), in order."""
        content: list[dict[str, Any]] = [{"type": "text", "text": text}]
        for p in image_paths:
            path = Path(p)
            b64 = base64.b64encode(path.read_bytes()).decode("utf-8")
            suf = path.suffix.lower()
            mime = "image/png" if suf == ".png" else "image/jpeg"
            content.append(
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
            )
        messages: list[dict[str, Any]] = []
        if system_msg is not None:
            messages.append({"role": "system", "content": system_msg})
        messages.append({"role": "user", "content": content})
        self.client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY", ""),
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        )
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=temperature,
        )
        return response.choices[0].message.content, response

CLIENT_DICT = {
    "gpt-3.5-turbo": GPT_Client,
    "gpt-4": GPT_Client,
    "gpt-4o": GPT4V_Client,
    "gpt-4.1-mini": GPT4V_Client,
    "gpt-5": GPT5V_Client,
    "gpt-5-nano": GPT5V_Client,
    "gpt-5.4-mini": GPT5_4V_Client,
    "gpt-5.4-nano": GPT5_4V_Client,
    "gpt-5.4-nano-2026-03-17": GPT5_4V_Client,
}