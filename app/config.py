from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    MPC_STAC_URL: str = "https://planetarycomputer.microsoft.com/api/stac/v1"
    SEARCH_WINDOW_DAYS: int = 7
    OUTPUT_DIR: str = "app/static"

settings = Settings()
