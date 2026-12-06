from pathlib import Path
from pydantic_settings import BaseSettings

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    LLM_MODE: str = "offline_mock"
    OLLAMA_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "gemma4:12b-it-qat"
    OLLAMA_NUM_CTX: int = 8192
    OLLAMA_KEEP_ALIVE: str = "30m"
    LLM_FALLBACK_TO_MOCK: bool = True
    GEMINI_API_KEY: str | None = None
    GEMINI_MODEL: str = "gemini-2.5-flash"
    CONTYER_DLL_PATH: str = "./engines/contyer_3d/Contyer.CLI.dll"
    MAX_CONCURRENT_RENDERS: int = 2
    MANIMATER_PYTHON: str = "./engines/math_2d/manimater/.venv/Scripts/python.exe"
    MANIMATER_DIR: str = "./engines/math_2d/manimater"
    RENDER_TIMEOUT_SEC: int = 180
    TTS_VOICE: str = "en-US-AriaNeural"
    MAX_JOBS: int = 200

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    @property
    def contyer_dll_resolved(self) -> str:
        p = Path(self.CONTYER_DLL_PATH)
        if not p.is_absolute():
            p = _PROJECT_ROOT / p
        return str(p)

    @property
    def manimater_python_resolved(self) -> str:
        p = Path(self.MANIMATER_PYTHON)
        if not p.is_absolute():
            p = _PROJECT_ROOT / p
        return str(p)

    @property
    def manimater_dir_resolved(self) -> str:
        p = Path(self.MANIMATER_DIR)
        if not p.is_absolute():
            p = _PROJECT_ROOT / p
        return str(p)


settings = Settings()
