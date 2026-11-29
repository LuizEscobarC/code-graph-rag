"""Typed settings read from the environment."""

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from code_graph_rag.shared_kernel import DomainError, ProjectId


class Settings(BaseSettings):
    """Configuration for the composition root. Variables use the ``CGR_`` prefix."""

    model_config = SettingsConfigDict(env_prefix="CGR_", frozen=True, extra="ignore")

    project_id: str = "default"

    @field_validator("project_id")
    @classmethod
    def _valid_project_id(cls, value: str) -> str:
        try:
            ProjectId(value)
        except DomainError as error:
            raise ValueError(str(error)) from error
        return value

    def project(self) -> ProjectId:
        return ProjectId(self.project_id)
