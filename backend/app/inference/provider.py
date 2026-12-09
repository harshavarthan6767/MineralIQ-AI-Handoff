"""Server-only, configurable inference transport shared by local and remote services."""
import json
import os
import pathlib
import re
import urllib.error
import urllib.request

_DOTENV_LOADED = False


def _load_dotenv():
    """Load non-empty KEY=VALUE entries from repo-root `.env` once (skip in CI/pytest)."""
    global _DOTENV_LOADED
    if _DOTENV_LOADED or os.getenv('PYTEST_CURRENT_TEST'):
        return
    _DOTENV_LOADED = True
    env_path = pathlib.Path(__file__).resolve().parents[3] / '.env'
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding='utf-8').splitlines():
        line = raw.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        k, v = line.split('=', 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and v:
            os.environ.setdefault(k, v)


class InferenceError(Exception):
    pass


class HTTPProvider:
    def __init__(self, endpoint, token='', timeout=90):
        self.endpoint = endpoint.rstrip('/')
        self.token = token
        self.timeout = timeout

    def health(self):
        request = urllib.request.Request(self.endpoint + '/health')
        try:
            with urllib.request.urlopen(request, timeout=min(self.timeout, 2)) as response:
                result = json.load(response)
            return {'available': result.get('status') == 'ok', 'generation_loaded': bool(result.get('generation_loaded'))}
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            return {'available': False, 'generation_loaded': False}

    def call(self, operation, payload):
        if operation not in ('generate', 'classify', 'encode', 'zero-shot'):
            raise ValueError('Unsupported inference operation')
        headers = {'Content-Type': 'application/json'}
        if self.token:
            headers['Authorization'] = 'Bearer ' + self.token
        request = urllib.request.Request(self.endpoint + '/v1/' + operation,
                                         data=json.dumps(payload).encode(), headers=headers, method='POST')
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.load(response)
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            raise InferenceError('Inference service unavailable or timed out') from exc
        if not isinstance(data, dict):
            raise InferenceError('Inference service returned an invalid response')
        return data


class OpenAICompatibleProvider:
    """Adapter for free or hosted OpenAI-compatible chat-completions APIs (Groq, Gemini, OpenRouter, Ollama)."""

    def __init__(self, base_url, api_key='', model='', timeout=45, provider_name='openai-compatible'):
        self.base_url = base_url.rstrip('/')
        self.api_key = (api_key or '').strip()
        self.model = model
        self.timeout = timeout
        self.provider_name = provider_name

    def health(self):
        is_local = 'localhost' in self.base_url or '127.0.0.1' in self.base_url
        return {
            'available': bool(self.api_key or is_local),
            'generation_loaded': True,
            'provider': self.provider_name,
            'model': self.model,
        }

    def _build_request(self, payload, stream=False):
        messages = payload.get('messages')
        if not messages:
            messages = [{'role': 'user', 'content': str(payload.get('prompt', ''))}]
        headers = {
            'Content-Type': 'application/json',
            'User-Agent': 'MineralIQ/2.0',
        }
        if self.api_key:
            headers['Authorization'] = 'Bearer ' + self.api_key
        body = {
            'model': self.model,
            'messages': messages,
            'max_tokens': int(payload.get('max_new_tokens', 450)),
            'temperature': float(payload.get('temperature', 0.2)),
            'stream': bool(stream),
        }
        if self.provider_name == 'nvidia' and os.getenv('NVIDIA_ENABLE_THINKING') != '1':
            body['chat_template_kwargs'] = {'enable_thinking': False}
        return urllib.request.Request(
            self.base_url + '/chat/completions',
            data=json.dumps(body).encode('utf-8'),
            headers=headers,
            method='POST',
        )

    def call(self, operation, payload):
        if operation != 'generate':
            raise ValueError('OpenAICompatibleProvider only supports generate')
        request = self._build_request(payload, stream=False)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.load(response)
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            raise InferenceError(f'{self.provider_name} API error: {exc}') from exc
        choices = data.get('choices') if isinstance(data, dict) else None
        if not choices or not isinstance(choices, list):
            raise InferenceError(f'{self.provider_name} returned no choices')
        raw_text = (choices[0].get('message') or {}).get('content') or ''
        text = re.sub(r'<think>.*?</think>', '', raw_text, flags=re.S | re.I).strip()
        if not text:
            raise InferenceError(f'{self.provider_name} returned an empty reply')
        return {'text': text, 'model': f'{self.provider_name}:{self.model}'}

    def stream_generate(self, payload):
        """Yield incremental text tokens via SSE from OpenAI-compatible chat/completions."""
        request = self._build_request(payload, stream=True)
        in_think = False
        emitted = 0
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                for raw_line in response:
                    line = raw_line.decode('utf-8', errors='ignore').strip()
                    if not line or not line.startswith('data:'):
                        continue
                    data_str = line[5:].strip()
                    if data_str == '[DONE]':
                        break
                    try:
                        chunk_obj = json.loads(data_str)
                    except ValueError:
                        continue
                    delta = ((chunk_obj.get('choices') or [{}])[0].get('delta') or {}).get('content') or ''
                    if not delta:
                        continue
                    if '<think>' in delta.lower():
                        in_think = True
                        delta = re.sub(r'<think>.*', '', delta, flags=re.S | re.I)
                    if in_think:
                        if '</think>' in delta.lower():
                            in_think = False
                            delta = re.sub(r'.*?</think>', '', delta, flags=re.S | re.I)
                        else:
                            continue
                    if delta:
                        emitted += 1
                        yield delta
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            if not emitted:
                raise InferenceError(f'{self.provider_name} streaming error: {exc}') from exc
        if not emitted:
            raise InferenceError(f'{self.provider_name} streamed no content')


def external_llm_provider():
    """Return an OpenAICompatibleProvider if a free/hosted LLM key or URL is configured."""
    _load_dotenv()
    timeout = float(os.getenv('MINERALIQ_LLM_TIMEOUT', '45'))
    custom_url = os.getenv('MINERALIQ_LLM_BASE_URL', '').strip()
    custom_key = os.getenv('MINERALIQ_LLM_API_KEY', '').strip()
    if custom_url and (custom_key or 'localhost' in custom_url or '127.0.0.1' in custom_url):
        return OpenAICompatibleProvider(
            custom_url,
            custom_key,
            os.getenv('MINERALIQ_LLM_MODEL', 'llama-3.3-70b-versatile').strip(),
            timeout=timeout,
            provider_name='custom-llm',
        )
    groq_key = os.getenv('GROQ_API_KEY', '').strip()
    if groq_key:
        return OpenAICompatibleProvider(
            'https://api.groq.com/openai/v1',
            groq_key,
            os.getenv('GROQ_MODEL', 'llama-3.3-70b-versatile').strip(),
            timeout=timeout,
            provider_name='groq',
        )
    gemini_key = os.getenv('GEMINI_API_KEY', '').strip()
    if gemini_key:
        return OpenAICompatibleProvider(
            'https://generativelanguage.googleapis.com/v1beta/openai',
            gemini_key,
            os.getenv('GEMINI_MODEL', 'gemini-2.0-flash').strip(),
            timeout=timeout,
            provider_name='gemini',
        )
    openrouter_key = os.getenv('OPENROUTER_API_KEY', '').strip()
    if openrouter_key:
        return OpenAICompatibleProvider(
            'https://openrouter.ai/api/v1',
            openrouter_key,
            os.getenv('OPENROUTER_MODEL', 'meta-llama/llama-3.3-70b-instruct:free').strip(),
            timeout=timeout,
            provider_name='openrouter',
        )
    nvidia_key = os.getenv('NVIDIA_API_KEY', '').strip()
    if nvidia_key:
        return OpenAICompatibleProvider(
            'https://integrate.api.nvidia.com/v1',
            nvidia_key,
            os.getenv('NVIDIA_MODEL', 'nvidia/nemotron-3.5-super-vl-120b-a12b').strip(),
            timeout=timeout,
            provider_name='nvidia',
        )
    return None


def provider_for(kind):
    if kind == 'assistant':
        ext = external_llm_provider()
        if ext is not None:
            return ext
    prefix = 'MINERALIQ_' + kind.upper()
    endpoint = os.getenv(prefix + '_ENDPOINT', os.getenv('MINERALIQ_INFERENCE_ENDPOINT', 'http://inference:8010'))
    return HTTPProvider(endpoint, os.getenv(prefix + '_TOKEN', os.getenv('MINERALIQ_INFERENCE_TOKEN', '')),
                        float(os.getenv(prefix + '_TIMEOUT', '90')))
