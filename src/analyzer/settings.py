from multiprocessing import cpu_count
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict, TomlConfigSettingsSource

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _default_toml_file() -> Path | None:
    """Return config.toml from CWD or the repo root if present, else None."""
    for candidate in (Path("config.toml"), _REPO_ROOT / "config.toml"):
        if candidate.is_file():
            return candidate
    return None


class DataSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    data_dir: str = "data"
    parallel_workers: int = 0

    def get_workers(self):
        if self.parallel_workers < 0:
            raise ValueError("parallel_workers must be >= 0")
        return self.parallel_workers or max(1, cpu_count() - 1)


class SourceSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    house_metadata_url: str = (
        "https://disclosures-clerk.house.gov/public_disc/financial-pdfs/{year}FD.ZIP"
    )
    house_pdf_url: str = (
        "https://disclosures-clerk.house.gov/public_disc/ptr-pdfs/{year}/{doc_id}.pdf"
    )


class Settings(BaseSettings):
    """Precedence: init > env (DATA__*) > config.toml > secrets.

    Env must outrank toml so explicit DATA__* overrides are honored.
    """

    model_config = SettingsConfigDict(env_nested_delimiter="__", extra="ignore")

    data: DataSettings = Field(default_factory=DataSettings)
    sources: SourceSettings = Field(default_factory=SourceSettings)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls,
        init_settings,
        env_settings,
        dotenv_settings,
        file_secret_settings,
    ):
        # Standard pydantic order: env above file so DATA__* beats config.toml.
        toml_file = _default_toml_file()
        sources = [init_settings, env_settings]
        if toml_file is not None:
            sources.append(TomlConfigSettingsSource(settings_cls, toml_file=toml_file))
        sources.append(file_secret_settings)
        return tuple(sources)
