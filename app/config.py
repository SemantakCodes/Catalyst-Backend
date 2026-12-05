from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    LLM_MODE: str = "offline_mock"
    OLLAMA_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "qwen2.5vl:7b"
    GEMINI_API_KEY: str | None = None
    GEMINI_MODEL: str = "gemini-2.5-flash"
    CONTYER_DLL_PATH: str = "./engines/contyer_3d/Contyer.CLI.dll"
    MAX_CONCURRENT_RENDERS: int = 2

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
