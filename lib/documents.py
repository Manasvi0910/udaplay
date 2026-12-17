from pydantic import BaseModel


class GameDocument(BaseModel):
    """A single game record, as stored in games/*.json."""

    id: str
    name: str
    platform: str
    genre: str
    publisher: str
    developer: str
    year_of_release: int
    description: str

    def to_text(self) -> str:
        """Flatten the record into a single passage for embedding."""
        return (
            f"{self.name} is a {self.genre} game developed by {self.developer} and "
            f"published by {self.publisher}. It was released in {self.year_of_release} "
            f"for {self.platform}. {self.description}"
        )

    def to_metadata(self) -> dict:
        return {
            "name": self.name,
            "platform": self.platform,
            "genre": self.genre,
            "publisher": self.publisher,
            "developer": self.developer,
            "year_of_release": self.year_of_release,
        }
