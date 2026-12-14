"""Batch inputs of the API: bounded parsing of title files (CSV / TXT) and upload limits (T22).

Everything here is testable without a server. Two layers protect the API from oversized input:
``BodySizeLimitMiddleware`` bounds the bytes read from the socket, then ``parse_titles_file``
bounds what is parsed. Error ``detail`` messages are in French, name line numbers and limits,
and **never contain the content of a file** (a title may be personal data).
"""

from __future__ import annotations

import csv
import io
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from stacktagger.api.schemas import TITLE_MAX_LENGTH, TITLE_MIN_LENGTH

MULTIPART_OVERHEAD_BYTES = 65_536  # boundaries and the ``model`` / ``top_k`` form fields
ALLOWED_EXTENSIONS = {".csv": "csv", ".txt": "txt"}
ALLOWED_CONTENT_TYPES = frozenset(
    {
        "text/csv",
        "text/plain",
        "application/csv",
        "application/vnd.ms-excel",  # what some browsers send for .csv
        "application/octet-stream",
    }
)
LIMITED_PATHS = frozenset({"/predict/batch", "/predict/file"})
TITLE_COLUMN = "title"
MAX_REPORTED_LINES = 10  # line numbers listed in a 422 detail


@dataclass(frozen=True)
class UploadLimits:
    """Bounds of a batch: file size and number of titles (``configs/serving.yaml``)."""

    max_bytes: int
    max_titles: int

    @property
    def max_body_bytes(self) -> int:
        """Largest accepted request body: the file plus the multipart framing."""
        return self.max_bytes + MULTIPART_OVERHEAD_BYTES


class UploadError(Exception):
    """An input the API refuses; ``detail`` is a client-safe French message."""

    status_code = 400

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class PayloadTooLargeError(UploadError):
    status_code = 413


class UnsupportedMediaTypeError(UploadError):
    status_code = 415


class InvalidUploadError(UploadError):
    status_code = 422


def check_batch_size(n_titles: int, limits: UploadLimits) -> None:
    """Raise ``PayloadTooLargeError`` (413) when a batch holds more than ``max_titles`` titles."""
    if n_titles > limits.max_titles:
        raise PayloadTooLargeError(
            f"Trop de titres : {limits.max_titles} au maximum par lot ({n_titles} reçus)."
        )


def _too_many_titles(limits: UploadLimits) -> PayloadTooLargeError:
    return PayloadTooLargeError(f"Trop de titres : {limits.max_titles} au maximum par lot.")


def _normalized_content_type(content_type: str | None) -> str | None:
    if not content_type:
        return None
    return content_type.split(";", 1)[0].strip().lower() or None


def _file_format(filename: str | None, content_type: str | None) -> str:
    """``"csv"`` or ``"txt"`` from the extension, after checking the declared content type."""
    extension = os.path.splitext((filename or "").replace("\\", "/").rsplit("/", 1)[-1])[1].lower()
    file_format = ALLOWED_EXTENSIONS.get(extension)
    if file_format is None:
        raise UnsupportedMediaTypeError(
            "Format de fichier non pris en charge : extensions acceptées .csv et .txt."
        )
    declared = _normalized_content_type(content_type)
    if declared is not None and declared not in ALLOWED_CONTENT_TYPES:
        raise UnsupportedMediaTypeError(
            "Type de contenu non pris en charge : text/csv ou text/plain attendu."
        )
    return file_format


def _decode(content: bytes) -> str:
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InvalidUploadError("Encodage invalide : le fichier doit être en UTF-8.") from exc
    if "\x00" in text:
        raise InvalidUploadError("Fichier invalide : il contient un octet nul.")
    return text


def _txt_rows(text: str) -> Iterator[tuple[int, str]]:
    for line_number, line in enumerate(text.split("\n"), start=1):
        title = line.strip()
        if title:
            yield line_number, title


def _csv_rows(text: str) -> Iterator[tuple[int, str]]:
    reader = csv.reader(io.StringIO(text, newline=""))
    column: int | None = None
    try:
        for row in reader:
            if not any(cell.strip() for cell in row):
                continue
            if column is None:
                header = [cell.strip().lower() for cell in row]
                if TITLE_COLUMN not in header:
                    raise InvalidUploadError(f"Colonne « {TITLE_COLUMN} » absente de l'en-tête.")
                column = header.index(TITLE_COLUMN)
                continue
            yield reader.line_num, (row[column].strip() if column < len(row) else "")
    except csv.Error as exc:
        raise InvalidUploadError(f"CSV mal formé (ligne {reader.line_num}).") from exc


def parse_titles_file(
    filename: str | None, content_type: str | None, content: bytes, limits: UploadLimits
) -> list[str]:
    """Titles of an uploaded ``.csv`` (``title`` column) or ``.txt`` (one title per line) file.

    Raises:
        UnsupportedMediaTypeError: extension or declared content type not accepted (415).
        PayloadTooLargeError: file larger than ``max_bytes``, or more than ``max_titles`` titles
            (counted while reading: parsing stops at the first excess title) (413).
        InvalidUploadError: empty file, not UTF-8, NUL byte, malformed CSV, no ``title``
            column, no title, or titles outside the length bounds (422; line numbers only).
    """
    file_format = _file_format(filename, content_type)
    if len(content) > limits.max_bytes:
        raise PayloadTooLargeError(
            f"Fichier trop volumineux : {limits.max_bytes} octets au maximum."
        )
    if not content:
        raise InvalidUploadError("Fichier vide.")
    text = _decode(content)

    rows = _csv_rows(text) if file_format == "csv" else _txt_rows(text)
    titles: list[str] = []
    invalid_lines: list[int] = []
    for line_number, title in rows:
        if len(titles) >= limits.max_titles:
            raise _too_many_titles(limits)
        titles.append(title)
        if not TITLE_MIN_LENGTH <= len(title) <= TITLE_MAX_LENGTH and (
            len(invalid_lines) < MAX_REPORTED_LINES
        ):
            invalid_lines.append(line_number)
    if invalid_lines:
        raise InvalidUploadError(
            f"Titres invalides (entre {TITLE_MIN_LENGTH} et {TITLE_MAX_LENGTH} caractères) "
            f"aux lignes : {', '.join(map(str, invalid_lines))}."
        )
    if not titles:
        raise InvalidUploadError("Aucun titre trouvé dans le fichier.")
    return titles


class BodySizeLimitMiddleware:
    """Pure ASGI middleware: 413 before the body of a limited ``POST`` is read in full.

    ``Content-Length`` is checked first (nothing is read when it is over the limit); then the
    bytes actually received are counted, so a lying header or a chunked body is also cut at the
    limit. The 413 is written by this middleware itself and the app sees a disconnection: an
    exception raised from ``receive`` would not survive the ``BaseHTTPMiddleware`` layers or
    FastAPI's body parsing, which turn it into a 400.
    """

    def __init__(
        self, app: ASGIApp, *, paths: frozenset[str], max_body_bytes: Callable[[], int]
    ) -> None:
        self.app = app
        self.paths = paths
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] not in self.paths:
            await self.app(scope, receive, send)
            return

        limit = self.max_body_bytes()
        declared = dict(scope["headers"]).get(b"content-length")
        if declared is not None and declared.isdigit() and int(declared) > limit:
            await self._reject(send)
            return

        received = 0
        started = False  # the app began its own response
        rejected = False  # we answered 413

        async def counting_receive() -> Message:
            nonlocal received, rejected
            if rejected:
                return {"type": "http.disconnect"}
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    if not started:
                        rejected = True
                        await self._reject(send)
                    return {"type": "http.disconnect"}
            return message

        async def tracking_send(message: Message) -> None:
            nonlocal started
            if rejected:
                return  # whatever the app emits after the 413 is dropped
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, counting_receive, tracking_send)
        except Exception:
            if not rejected:
                raise  # the app failed for another reason; only our own 413 is swallowed

    @staticmethod
    async def _reject(send: Send) -> None:
        body = b'{"detail":"Corps de requ\\u00eate trop volumineux."}'
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
