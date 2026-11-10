import os
from dotenv import load_dotenv

# 加载项目根目录下的.env
load_dotenv()


class ModelConfig:

    @staticmethod
    def get_provider():
        return os.getenv("MODEL_PROVIDER", "online")

    @staticmethod
    def get_config():

        provider = ModelConfig.get_provider()

        if provider == "online":
            return {
                "base_url": os.getenv("ONLINE_BASE_URL"),
                "api_key": os.getenv("ONLINE_API_KEY"),
                "model": os.getenv("ONLINE_MODEL")
            }

        elif provider == "local":
            return {
                "base_url": os.getenv("LOCAL_BASE_URL"),
                "api_key": os.getenv("LOCAL_API_KEY", "ollama"),
                "model": os.getenv("LOCAL_MODEL")
            }

        raise ValueError(
            f"Unsupported model provider: {provider}"
        )