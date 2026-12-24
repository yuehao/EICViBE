"""Where a machine's engineering data are recorded, outside its folder (ADR 0024).

Engineers keep their data in their own systems: workbooks, a document or parts system, a field code.
A machine folder keeps the numbers the beam or a check needs, and says of each where it is recorded;
the rest is a link. An :class:`ExternalSource` is named once, and referred to as ``name`` or
``name#record``: ``lines#magnets_feb2026/LTR_DIP04`` is that row of that sheet of the workbook ``lines``.
"""

import datetime
from typing import Annotated, Any, Self
from urllib.parse import quote

from pydantic import Field, StringConstraints, model_validator

from eicvibe.domain.lattice._base import DomainModel

#: A source's name, and after ``#`` where in it: a sheet and row, a page, a part number.
SourceRef = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][\w.-]*(#\S(.*\S)?)?$")]
SourceName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][\w.-]*$")]
_Text = Annotated[str, StringConstraints(min_length=1)]


def split_ref(ref: str) -> tuple[str, str | None]:
    """A reference's source name, and the record in it (None: the source as a whole)."""
    name, _, record = ref.partition("#")
    return name, record or None


class ExternalSource(DomainModel):
    """A workbook, a document, a system's records or a tool that engineers keep."""

    title: _Text
    file: _Text | None = Field(None, description="Its path, relative to the machine folder")
    url: str | None = Field(
        None,
        pattern=r"^https?://\S+$",
        description="Its address; {record} in it takes the record's name, so a reference opens its record",
    )
    document: _Text | None = Field(None, description="Its number in a document system")
    tool: SourceName | None = Field(
        None, description="The engineering tool that computes it, by the name this computer knows it by"
    )
    inputs: dict[str, Any] = Field(default_factory=dict, description="What the tool is given")
    owner: _Text | None = Field(None, description="Who answers for it")
    revision: _Text | None = None
    read: datetime.date | None = Field(None, description="When the folder's numbers were last taken from it")
    sha256: str | None = Field(None, pattern=r"^[0-9a-f]{64}$", description="Its file's, when it was read")

    @model_validator(mode="after")
    def _somewhere(self) -> Self:
        if not (self.file or self.url or self.document or self.tool):
            raise ValueError("say where it is: a file, a url, a document number or a tool")
        if self.inputs and not self.tool:
            raise ValueError("inputs go with a tool")
        if self.sha256 and not self.file:
            raise ValueError("sha256 goes with a file")
        return self

    def address(self, record: str | None = None) -> str | None:
        """The web address of ``record``, or of the source as a whole where it has none per record."""
        if self.url is None or "{record}" not in self.url:
            return self.url
        return self.url.replace("{record}", quote(record, safe="")) if record else None
